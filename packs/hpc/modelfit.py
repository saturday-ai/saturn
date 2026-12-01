"""
Model fit — will a model fit on a GPU, with the arithmetic shown.

vram_fit estimates what llama.cpp needs to serve a model: weights + KV cache + a fixed
overhead, each in GiB, then checks every GPU in a cluster profile. gguf_info reads a GGUF file's
header (metadata only, never the weights). Both need the `gguf` package only for a model file:
without it vram_fit still works from the numbers, and gguf_info says how to install it.
"""

from __future__ import annotations

import math

from packs._common import tables
from packs._common.profile import num
from packs.hpc import clusters
from tools.toolspec import ToolError, register_tool

GIB = 1024 ** 3
OVERHEAD_GIB = 0.5     # compute buffers and the CUDA context: a starting allowance, stated in
                       # every result; calibrate against one real run (see the spec's As built)

LLAMA_CPP_QUANT = "https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md"
# Bits per weight measured by llama.cpp on meta-llama/Llama-3.1-8B (the quantize README's
# table, read 2026-12-01; block scales included). BF16 has no row there: it stores 16 bits per
# weight like F16, and F16's measured 16.0005 is used for both.
BPW = {
    "Q4_K_M": 4.8944,
    "Q5_K_M": 5.7036,
    "Q6_K": 6.5633,
    "Q8_0": 8.5008,
    "F16": 16.0005,
    "BF16": 16.0005,
}

# Architectures whose every layer is attention (the dense KV formula holds). Sliding-window
# models (gemma2/3, some mistral) cache less than this — the dense figure is the safe side.
DENSE = frozenset({"llama", "mistral", "mistral3", "qwen2", "qwen3", "qwen2moe", "qwen3moe",
                   "gemma", "gemma2", "gemma3", "phi3", "starcoder2", "command-r", "cohere2",
                   "olmo", "olmo2", "granite", "granitemoe", "stablelm", "internlm2",
                   "exaone", "smollm3", "gpt-oss", "glm4", "glm4moe"})


def _gguf():
    try:
        import gguf
    except ImportError:
        raise ToolError("reading a GGUF file needs the gguf package: pip install "
                        "'saturn-agent[hpc]' (or pip install gguf)") from None
    return gguf


def _field(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    try:
        return f.contents()
    except Exception:
        return None


def read_header(file_path: str) -> dict:
    """The metadata vram_fit and gguf_info need, from a GGUF file's header."""
    gguf = _gguf()
    path = tables.resolve_input(file_path)
    try:
        reader = gguf.GGUFReader(str(path), "r")
    except Exception as exc:
        raise ToolError(f"{path.name} is not a readable GGUF file: {exc}") from None
    arch = _field(reader, "general.architecture")
    if not arch:
        raise ToolError(f"{path.name} has no general.architecture: not a model GGUF")
    get = lambda k: _field(reader, f"{arch}.{k}")
    heads = get("attention.head_count")
    kv = get("attention.head_count_kv")
    emb = get("embedding_length")
    key_len = get("attention.key_length")
    head_dim = key_len
    if head_dim is None and emb and heads:
        h = max(heads) if isinstance(heads, list) else heads
        head_dim = emb // h if h else None
    ftype = _field(reader, "general.file_type")
    try:
        quant = gguf.LlamaFileType(int(ftype)).name.removeprefix("MOSTLY_") if ftype is not None else None
    except ValueError:
        quant = str(ftype)
    params = sum(int(t.n_elements) for t in reader.tensors)
    return {"file": tables.shown_path(path), "architecture": arch,
            "parameters": params, "quantization": quant,
            "file_size_bytes": path.stat().st_size,
            "n_layers": get("block_count"), "n_kv_heads": kv, "head_dim": head_dim,
            "context_length": get("context_length"),
            "full_attention_interval": get("full_attention_interval"),
            "chat_template": _field(reader, "tokenizer.chat_template") is not None}


def _attention(h: dict) -> "tuple[int, float, str]":
    """(attention layers, mean KV heads per attention layer, how they were counted) — refused
    for an architecture whose layers cannot be counted from the header."""
    layers, kv, arch = h["n_layers"], h["n_kv_heads"], h["architecture"]
    if not layers or kv is None or not h["head_dim"]:
        raise ToolError(f"{h['file']} does not give the layer count, KV heads and head size "
                        "the KV formula needs; pass n_layers, n_kv_heads and head_dim")
    if isinstance(kv, list):                       # per layer: 0 marks a non-attention layer
        attn = [x for x in kv if x]
        return len(attn), sum(attn) / len(attn), (
            f"{len(attn)} of {layers} layers are attention (head_count_kv per layer; 0 marks a "
            "recurrent / linear layer, which keeps no KV cache)")
    interval = h.get("full_attention_interval")
    if interval:
        n = int(layers) // int(interval)
        return n, kv, (f"hybrid {arch}: every {interval}th of {layers} layers is full attention "
                       f"→ {n} attention layers; the others keep a fixed-size state, not a KV "
                       "cache")
    if arch in DENSE:
        return int(layers), kv, f"{arch}: every one of {layers} layers is attention"
    raise ToolError(f"architecture {arch!r} is not one whose layers vram_fit can count: a "
                    "hybrid or linear-attention model would be overestimated by the dense "
                    "formula. Pass n_layers (its attention layers only), n_kv_heads and "
                    "head_dim, from the model's config.")


@register_tool("read_only")
def vram_fit(params_b: float = 0.0, quant: str = "Q4_K_M", context: int = 8192,
             n_layers: int = 0, n_kv_heads: int = 0, head_dim: int = 0, kv_bytes: int = 2,
             gguf_file: str = "", cluster: str = "armis2") -> dict:
    """Estimates the GPU memory to serve a model with llama.cpp: weights (params_b billion
    parameters x the quantization's bits per weight / 8; quant one of Q4_K_M, Q5_K_M, Q6_K,
    Q8_0, F16, BF16 — or the file's size when gguf_file is given) + KV cache (2 x attention
    layers x KV heads x head_dim x context x kv_bytes; kv_bytes 2 for fp16, 1 for q8_0) + a
    fixed 0.5 GiB overhead, in GiB, with the arithmetic. Pass n_layers, n_kv_heads and head_dim
    from the model's config, or gguf_file to read them. Then, for each GPU in the cluster
    profile ("armis2", "greatlakes"): fits, does not fit, or fits with a shorter context (the
    longest that fits)."""
    try:
        context, kv_bytes = int(context), float(kv_bytes)
    except (TypeError, ValueError):
        raise ToolError("context and kv_bytes must be numbers") from None
    if context < 1 or kv_bytes <= 0:
        raise ToolError("context must be 1 or more tokens and kv_bytes above 0")
    work, notes = [], []
    if str(gguf_file or "").strip():
        h = read_header(gguf_file)
        weights = h["file_size_bytes"]
        work.append(f"weights = the GGUF file's size = {weights:,} bytes")
        layers, kv_heads, how = _attention(h)
        head = int(h["head_dim"])
        notes.append(how)
        if h.get("context_length") and context > int(h["context_length"]):
            notes.append(f"context {context} is above the model's trained {h['context_length']}")
    else:
        q = str(quant or "").strip().upper().replace("-", "_")
        if q not in BPW:
            raise ToolError(f"quant {quant!r} has no measured bits per weight here; use one of "
                            f"{', '.join(BPW)}, or pass gguf_file")
        try:
            p = float(params_b)
        except (TypeError, ValueError):
            p = 0.0
        if p <= 0:
            raise ToolError("params_b must be the parameter count in billions (e.g. 8 for an "
                            "8B model), or pass gguf_file")
        weights = p * 1e9 * BPW[q] / 8
        work.append(f"weights = {num(p)}e9 params × {BPW[q]} bits ({q}, measured by llama.cpp; "
                    f"{LLAMA_CPP_QUANT}) ÷ 8 = {weights:,.0f} bytes")
        try:
            layers, kv_heads, head = int(n_layers), float(n_kv_heads), int(head_dim)
        except (TypeError, ValueError):
            layers = kv_heads = head = 0
        if layers <= 0 or kv_heads <= 0 or head <= 0:
            raise ToolError("the KV cache needs n_layers, n_kv_heads and head_dim from the "
                            "model's config (config.json: num_hidden_layers, "
                            "num_key_value_heads, head_dim or hidden_size / "
                            "num_attention_heads), or gguf_file")
        notes.append("n_layers counts attention layers: for a hybrid model pass only those")
    per_token = 2 * layers * kv_heads * head * kv_bytes
    kv = per_token * context
    work.append(f"KV cache = 2 (K and V) × {layers} layers × {num(kv_heads)} KV heads × {head} "
                f"head dim × {num(kv_bytes)} bytes = {per_token:,.0f} bytes per token × "
                f"{context:,} tokens = {kv:,.0f} bytes")
    over = OVERHEAD_GIB * GIB
    total = weights + kv + over
    work.append(f"total = weights + KV + {OVERHEAD_GIB} GiB overhead = {total / GIB:.2f} GiB "
                "(1 GiB = 1024³ bytes)")
    profile = clusters.load(cluster)
    gpus = {}
    for name, entry in profile.get("gpu_memory_gb", {}).items():
        mem = float(clusters.value(entry)) * GIB
        if total <= mem:
            gpus[name] = {"memory": f"{clusters.value(entry)} GB", "verdict": "fits",
                          "headroom": f"{(mem - total) / GIB:.2f} GiB"}
            continue
        room = mem - weights - over
        longest = int(room // per_token) // 256 * 256 if room > 0 else 0
        if longest >= 512:
            gpus[name] = {"memory": f"{clusters.value(entry)} GB",
                          "verdict": "fits with a shorter context",
                          "longest_context": longest,
                          "work": f"({num(mem / GIB)} − {weights / GIB:.2f} − {OVERHEAD_GIB}) "
                                  f"GiB ÷ {per_token:,.0f} bytes per token, rounded down to a "
                                  "multiple of 256"}
        else:
            need = math.ceil(total / mem)
            gpus[name] = {"memory": f"{clusters.value(entry)} GB", "verdict": "does not fit",
                          "note": (f"the weights alone take {weights / GIB:.2f} GiB"
                                   if weights + over > mem else "no room for a useful context")
                                  + f"; split across {need} GPUs it might (llama.cpp "
                                    "--split-mode layer; per-GPU overhead not modelled)"}
    out = {"weights": f"{weights / GIB:.2f} GiB", "kv_cache": f"{kv / GIB:.2f} GiB",
           "overhead": f"{OVERHEAD_GIB:.2f} GiB", "total": f"{total / GIB:.2f} GiB",
           "context": context, "work": work, "cluster": profile["name"], "gpus": gpus,
           "notes": notes + ["GPU memory is taken at its full size; the driver keeps a few "
                             "hundred MB, so a fit within 0.5 GiB is tight. An estimate, not a "
                             "measurement."]}
    stale = clusters.stale_note(profile)
    if stale:
        out["notes"].append(stale)
    return out


@register_tool("read_only")
def gguf_info(file_path: str) -> dict:
    """Reads a GGUF model file's header — metadata only, never the weights: architecture,
    parameter count, quantization type, file size, layer count, KV heads, head dim, trained
    context length, and whether it carries a chat template."""
    h = read_header(file_path)
    size = h.pop("file_size_bytes")
    h["file_size"] = f"{size / GIB:.2f} GiB ({size:,} bytes)"
    h["parameters"] = f"{h['parameters']:,} ({h['parameters'] / 1e9:.2f}B)"
    if h.get("full_attention_interval") is None:
        h.pop("full_attention_interval")
    return h
