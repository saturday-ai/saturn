"""
The hpc pack (packs/hpc/) — offline: no subprocess in any tool, no network. `bash -n` runs in
this test only, to check a written script parses.
"""

import shutil
import subprocess
from datetime import date

import numpy as np
import pytest

from core import workspace
from stores import snapshots

SLURM = ["sbatch_script", "explain_slurm"]
MODELFIT = ["vram_fit", "gguf_info"]


@pytest.fixture
def ws(tmp_path, isolated_paths):
    root = tmp_path / "launch"
    root.mkdir()
    workspace.set_root(root)
    return root


def _call(name, **args):
    from tools.registry import all_by_name

    return all_by_name[name].invoke(args)


def _refused(name, **args) -> str:
    from tools.toolspec import ToolError

    with pytest.raises(ToolError) as exc:
        _call(name, **args)
    return str(exc.value)


# ── the pack and its profiles ────────────────────────────────────────────────────────────────


def test_the_pack_loads_off_by_default_and_the_base_prompt_does_not_move():
    import packs
    from core import messages
    from tools import registry, toolspec

    assert "hpc" in packs.loaded()
    for key, names in (("slurm", SLURM), ("modelfit", MODELFIT)):
        assert toolspec.TOOLKITS[key].pack == "hpc"
        assert [t.name for t in registry.toolkit_tools(key)] == names
        assert not registry.toolkit_on(key)
        for n in names:
            assert n in toolspec.TOOLKITS[key].prompt and n not in messages._AGENT_SYS
    assert registry.DECLARED_RISK["sbatch_script"] == "side_effecting"
    assert all(registry.DECLARED_RISK[n] == "read_only" for n in ["explain_slurm"] + MODELFIT)


def test_no_pack_tool_runs_a_subprocess_or_touches_the_network():
    import ast
    from pathlib import Path

    banned = {"subprocess", "httpx", "urllib", "requests", "socket", "http"}
    for f in (Path(__file__).resolve().parents[1] / "packs" / "hpc").rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                assert not {a.name.split(".")[0] for a in node.names} & banned, f.name
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in banned, f.name
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("system", "popen", "spawnv", "execv"), f.name


@pytest.mark.parametrize("name", ["armis2", "greatlakes"])
def test_every_profile_value_has_a_source(name):
    from packs.hpc import clusters

    p = clusters.load(name)
    assert p["sources"] and all(u.startswith("https://") for u in p["sources"].values())

    def walk(node, where):
        if isinstance(node, dict) and "value" in node:
            assert node.get("source") in p["sources"], where
            return
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{where}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{where}[{i}]")

    for key in ("requires_account", "gpu_request", "partitions", "gpu_memory_gb", "notes"):
        walk(p[key], key)


def test_a_stale_profile_adds_a_note(ws, monkeypatch):
    from packs.hpc import clusters

    monkeypatch.setattr(clusters, "today", lambda: date(2026, 12, 15))
    out = _call("vram_fit", params_b=1, n_layers=4, n_kv_heads=1, head_dim=64)
    assert not any("last checked" in n for n in out["notes"])
    monkeypatch.setattr(clusters, "today", lambda: date(2027, 7, 1))       # 212 days on
    out = _call("vram_fit", params_b=1, n_layers=4, n_kv_heads=1, head_dim=64)
    assert any("profile last checked 2026-12-01" in n for n in out["notes"])


# ── sbatch_script ────────────────────────────────────────────────────────────────────────────

_JOB = dict(job_name="train", command="python train.py", account="abc123")


def test_sbatch_script_writes_a_script_bash_can_parse_and_makes_logs(ws):
    snapshots.begin_turn("script")
    out = _call("sbatch_script", out_file="jobs/train.sh", partition="gpu", time="4:00:00",
                cpus=8, mem="32G", gpus=1, modules="python/3.11 cuda", email="me@umich.edu",
                **_JOB)
    script = (ws / "jobs" / "train.sh").read_text()
    assert script.startswith("#!/bin/bash\n#SBATCH --job-name=train\n")
    for line in ("--account=abc123", "--partition=gpu", "--time=0-04:00:00", "--cpus-per-task=8",
                 "--mem=32G", "--gres=gpu:1", "--output=logs/%x-%j.out",
                 "--error=logs/%x-%j.err", "--mail-user=me@umich.edu"):
        assert f"#SBATCH {line}\n" in script, line
    assert "module load python/3.11\nmodule load cuda\n" in script
    assert "set -euo pipefail" in script and "\npython train.py\n" in script
    assert (ws / "jobs" / "logs").is_dir()
    assert out["submit"] == "cd jobs && sbatch train.sh" and len(out["flags"]) >= 10
    if shutil.which("bash"):
        assert subprocess.run(["bash", "-n", str(ws / "jobs" / "train.sh")]).returncode == 0
    snapshots.undo_last()
    assert not (ws / "jobs" / "train.sh").exists()


@pytest.mark.parametrize("args, said", [
    (dict(partition="gpu", time="20-00:00:00", gpus=1), "maximum of 14-00:00:00 (14 days)"),
    (dict(partition="debug", time="5:00:00"), "maximum of 04:00:00"),
    (dict(partition="nosuch"), "has no partition 'nosuch'"),
    (dict(partition="standard", gpus=1), "the GPU partitions are gpu"),
    (dict(partition="gpu", gpus=0), "for GPU jobs only"),
    (dict(partition="gpu", gpus=4), "more than the 3 GPUs on one gpu node"),
    (dict(partition="standard", cpus=48), "more than the 24 CPUs per node"),
    (dict(partition="standard", mem="200G"), "more than the 122.8G memory per node"),
    (dict(partition="standard", time="soon"), "not a Slurm time"),
    (dict(partition="standard", mem="lots"), "not a Slurm memory size"),
    (dict(partition="standard", account=""), "account is required"),
    (dict(partition="standard", account="abc; rm -rf ~"), "not a Slurm account name"),
    (dict(partition="standard", modules="python && curl x"), "not module names"),
    (dict(cluster="lighthouse"), "no cluster profile"),
])
def test_sbatch_script_refuses_each_limit_naming_it(ws, args, said):
    job = {**_JOB, **args}
    msg = _refused("sbatch_script", out_file="x.sh", **job)
    assert said in msg
    if "maximum" in said or "more than" in said:
        assert "documentation.its.umich.edu" in msg          # the limit's source
    assert not (ws / "x.sh").exists()


def test_great_lakes_debug_has_per_job_limits(ws):
    said = _refused("sbatch_script", out_file="x.sh", cluster="greatlakes", partition="debug",
                    cpus=16, **_JOB)
    assert "8 CPUs per job" in said


@pytest.mark.parametrize("text, secs", [("90", 5400), ("10:00", 600), ("04:00:00", 14400),
                                        ("2-00", 172800), ("1-02:30", 95400),
                                        ("14-00:00:00", 1209600)])
def test_slurm_time_formats(text, secs):
    from packs.hpc.slurm import parse_time

    assert parse_time(text) == secs


# ── explain_slurm ────────────────────────────────────────────────────────────────────────────


def _ids(out):
    return [m["found"] for m in out["matches"]]


@pytest.mark.parametrize("text", [
    "4512345 train gpu abc 8 OUT_OF_MEMORY 0:125", "x  OUT_OF_ME+  0:125",
    "4512345 train TIMEOUT 0:0", "4512 train FAILED 1:0", "4512 NODE_FAIL 0:0",
    "4512 CANCELLED by 1001", "4512 PREEMPTED 0:0",
    "  12 gpu train me PD 0:00 1 (Resources)", "  12 gpu train me PD 0:00 1 (Priority)",
    "  12 gpu train me PD 0:00 1 (Dependency)", "Reason=ReqNodeNotAvail",
    "(QOSMaxGRESPerUser)", "(AssocGrpCPULimit)", "(AssocGrpBillingMinutes)",
    "(InvalidAccount)", "(DependencyNeverSatisfied)",
    "slurmstepd: error: Detected 1 oom-kill event in StepId=4.batch",
    "slurmstepd: error: *** JOB 4 ON gl1 CANCELLED AT 2026 DUE TO TIME LIMIT ***",
    "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
    "Lmod has detected the following error: The following module(s) are unknown",
    "cp: /nfs/turbo/lab/data: Permission denied",
    "OSError: [Errno 28] No space left on device",
    "the job exited with exit code 127", "ExitCode=139:0", "exit code 126", "exit status 2",
    "4512 COMPLETED 0:0",
])
def test_every_table_entry_is_matched(text):
    assert _call("explain_slurm", text=text)["matches"]


def test_every_table_entry_has_a_test_above():
    from packs.hpc import slurm_codes

    covered = " ".join(test_every_table_entry_is_matched.pytestmark[0].args[1])
    for c in slurm_codes.TABLE:
        assert c.id.split("-")[0].lower() in covered.lower() or c.kind == "log", c.id
    assert set(slurm_codes.EXIT_TABLE) == {0, 1, 2, 126, 127, 137, 139}


def test_several_matches_come_back_in_order_with_the_rest_unmatched():
    text = ("4512345 train gpu abc 8 OUT_OF_ME+ 0:125\n"
            "some program chatter\n"
            "slurmstepd: error: Detected 1 oom-kill event in StepId=4512345.batch\n"
            "exit code 137\n")
    out = _call("explain_slurm", text=text)
    assert [m["kind"] for m in out["matches"]] == ["state", "log", "exit"]
    assert out["unmatched"] == ["some program chatter"]
    # a kill state's code:signal is not read as a successful exit
    assert all("Success" not in m["meaning"] for m in out["matches"])


def test_a_reason_word_inside_a_sentence_is_not_a_pending_reason():
    from tools.toolspec import NothingFound

    out = _call("explain_slurm", text="Priority for this paper is the Resources section.")
    assert isinstance(out, NothingFound)


def test_clean_output_is_nothing_found():
    from tools.toolspec import NothingFound

    assert isinstance(_call("explain_slurm", text="loading data\nepoch 1 loss 0.3\ndone"),
                      NothingFound)


# ── vram_fit and gguf_info ───────────────────────────────────────────────────────────────────


def test_the_kv_arithmetic_matches_the_hand_calculation(ws):
    out = _call("vram_fit", params_b=8, n_layers=32, n_kv_heads=8, head_dim=128, context=8192)
    assert out["kv_cache"] == "1.00 GiB"                    # 2·32·8·128·2 B × 8192 = 1 GiB
    assert "131,072 bytes per token" in out["work"][1]
    assert out["weights"] == f"{8e9 * 4.8944 / 8 / 1024 ** 3:.2f} GiB"


def test_a_shorter_context_is_the_longest_that_fits(ws):
    # 14B at Q8_0: 14e9 × 8.5008 / 8 = 14.876e9 B = 13.85 GiB; on a 16 GB V100,
    # room = 16 − 13.85 − 0.5 = 1.645 GiB; per token 2·48·8·128·2 = 196,608 B
    out = _call("vram_fit", params_b=14, quant="Q8_0", n_layers=48, n_kv_heads=8,
                head_dim=128, context=32768)
    v = out["gpus"]["v100"]
    room = 16 * 1024 ** 3 - 14e9 * 8.5008 / 8 - 0.5 * 1024 ** 3
    assert v["verdict"] == "fits with a shorter context"
    assert v["longest_context"] == int(room // 196608) // 256 * 256
    big = _call("vram_fit", params_b=70, n_layers=80, n_kv_heads=8, head_dim=128)
    assert big["gpus"]["v100"]["verdict"] == "does not fit"
    gl = _call("vram_fit", params_b=70, n_layers=80, n_kv_heads=8, head_dim=128,
               cluster="greatlakes")
    assert gl["gpus"]["a40"]["verdict"] == "fits"


def test_an_unknown_quant_or_missing_shape_is_refused(ws):
    assert "no measured bits per weight" in _refused("vram_fit", params_b=8, quant="Q3_X",
                                                     n_layers=1, n_kv_heads=1, head_dim=1)
    assert "n_layers, n_kv_heads and head_dim" in _refused("vram_fit", params_b=8)


def _gguf(path, arch="llama", kv=2, interval=None):
    gguf = pytest.importorskip("gguf")
    w = gguf.GGUFWriter(str(path), arch)
    w.add_block_count(4)
    w.add_context_length(4096)
    w.add_embedding_length(64)
    w.add_head_count(4)
    w.add_head_count_kv(kv)
    w.add_file_type(15)                                  # MOSTLY_Q4_K_M
    w.add_chat_template("{{ messages }}")
    if interval:
        w.add_uint32(f"{arch}.full_attention_interval", interval)
    w.add_tensor("token_embd.weight", np.zeros((8, 64), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path.name


def test_gguf_info_reads_the_header_only(ws):
    name = _gguf(ws / "tiny.gguf")
    assert (ws / name).stat().st_size < 16_000
    out = _call("gguf_info", file_path=name)
    assert out["architecture"] == "llama" and out["n_layers"] == 4
    assert out["n_kv_heads"] == 2 and out["head_dim"] == 16 and out["context_length"] == 4096
    assert out["quantization"] == "Q4_K_M" and out["chat_template"] is True
    assert out["parameters"].startswith("512 ")


def test_vram_fit_reads_a_gguf_and_counts_only_attention_layers(ws):
    dense = _call("vram_fit", gguf_file=_gguf(ws / "d.gguf"), context=1024)
    assert "2 (K and V) × 4 layers × 2 KV heads × 16 head dim" in dense["work"][1]
    hybrid = _call("vram_fit", gguf_file=_gguf(ws / "h.gguf", "lfm2", kv=[0, 2, 0, 2]),
                   context=1024)
    assert "× 2 layers × 2 KV heads" in hybrid["work"][1]
    nxt = _call("vram_fit", gguf_file=_gguf(ws / "n.gguf", "qwen3next", interval=4), context=1024)
    assert "× 1 layers" in nxt["work"][1]
    said = _refused("vram_fit", gguf_file=_gguf(ws / "m.gguf", "mamba2"))
    assert "not one whose layers vram_fit can count" in said
