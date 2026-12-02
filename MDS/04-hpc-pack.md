# `hpc` pack: running work and local models on Armis2 (ARC)

**For:** Advanced Research Computing (ARC). It runs Armis2, U-M's HIPAA-aligned HPC cluster,
which is the likely home for any Herth pilot that touches PHI. Emailed 2026-12-01 asking:
whether running an open-weight model in a Slurm job on Armis2's GPU nodes is acceptable,
which model sizes are practical, what the container and software rules are, and for a
pointer to the Medical School ARC liaison.

**Read first:** `00-README.md`.

## Why this pack

Two problems, both ours and our users':

1. **Researchers new to Slurm** lose days to job scripts and cryptic failures, such as an
   `OUT_OF_MEMORY` state, a job pending for `AssocGrpBillingMinutes`, or exit code 137. A
   small model will happily invent `#SBATCH` flags and partition names. This pack writes job
   scripts from a checked cluster profile and explains failures from a fixed table.
2. **"Which model fits on which GPU?"** We have to answer this for every client: our pipeline
   picks a model that fits their hardware once quantized. We asked ARC this exact question. A
   deterministic estimator answers it the same way every time and shows the arithmetic.

**The pack never submits a job or runs a command.** No subprocess, no network: per the
README, this keeps the trust stack's process and egress picture unchanged. Submitting stays
the user's job, or base Saturn's `run_shell`, behind the gate.

## Dependencies (`pyproject.toml` extra `hpc`)

`pyyaml` is already a base dependency. Add `gguf`, llama.cpp's Python reader for GGUF headers,
for `gguf_info`. If it's heavy or awkward, make `gguf_info` optional within the pack and say
so in "As built".

## The cluster profile: `packs/hpc/clusters/armis2.yaml`

The facts every tool checks against. **Every value carries its source URL and the date it was
checked.** A profile older than 180 days makes every tool add a "profile last checked <date>"
note.

```yaml
name: armis2
checked: 2026-12-01
sources:
  - https://documentation.its.umich.edu/armis2
  - https://www.its.umich.edu/advanced-research-computing/high-performance-computing/armis2/features-benefits
partitions:
  standard: {max_walltime: "14-00:00:00", gpus: 0}
  gpu:      {max_walltime: "14-00:00:00", gpu_types: ["v100"]}   # verify types and per-node counts
  largemem: {max_walltime: "14-00:00:00", mem_per_node: "1.5T"}
gpu_memory_gb: {v100: [16, 32], titanv: [12]}                   # verify which V100 variant Armis2 has
requires_account: true                                           # --account is mandatory
notes:
  - "Armis2 is for sensitive data; users are responsible for security and compliance of their code and data."
```

**Claude Code: fetch the two source pages and fill in or correct this file before writing the
tools.** The values above come from a search on 2026-12-01 and are only partly confirmed:

- Max walltime of 14 days per partition: confirmed.
- GPU types: confirmed partly. The docs list Titan V and V100 nodes; an older announcement
  mentions K40s.
- Per-node CPU, memory and GPU counts: not confirmed.

Anything you can't confirm stays out of the file. Don't guess it. Once ARC replies, update the
profile from their answer and cite the email.

Add `greatlakes.yaml` the same way. It's the non-sensitive cluster and many users will start
there.

## Toolkits

### `slurm`

#### `sbatch_script(out_file, job_name, command, account, cluster="armis2", partition="standard", time="01:00:00", cpus=1, mem="4G", gpus=0, modules="", email="")`: `side_effecting`

It validates against the profile:

- the partition exists
- `time` parses (`D-HH:MM:SS`, `HH:MM:SS`, minutes) and is within the partition's max
- `gpus > 0` only on a GPU partition
- `mem` parses and is within the node's memory if the profile knows it
- `account` is non-empty

Every violation raises `ToolError` naming the limit and its source.

It writes the script with:

- `#!/bin/bash`, the `#SBATCH` lines, `module load` lines, `set -euo pipefail`
- `echo` lines logging start, end and host
- the command

Output and error go to `logs/%x-%j.out` and `.err`, and the tool creates the `logs/` folder.

It returns:

- the script text
- one line per `#SBATCH` flag explaining it
- the command to submit (`sbatch <out_file>`), **as text**

File-writing rules are in the README.

#### `explain_slurm(text)`: `read_only`

`text` is what the user pastes or what `run_shell` returned: `squeue`, `sacct`, or `seff`
output, or the tail of a job's `.err` log. The tool matches it against a fixed table in
`packs/hpc/slurm_codes.py`. Each entry has a pattern, a plain meaning, a likely cause, a fix,
and a source URL (Slurm docs or ARC docs). The table covers at least:

- **Job states:** `OUT_OF_MEMORY`, `TIMEOUT`, `FAILED` with exit codes, `NODE_FAIL`,
  `CANCELLED`, `PREEMPTED`.
- **Pending reasons:** `Resources`, `Priority`, `Dependency`, `ReqNodeNotAvail`,
  `QOSMaxGRESPerUser`, `AssocGrpCPULimit`, `AssocGrpBillingMinutes` (the account's limit or
  funds, so contact ARC or the PI), `InvalidAccount`.
- **Exit codes:** 0, 1, 2, 126, 127 (command not found, often a missing `module load`), 137
  (SIGKILL, usually memory), 139 (segfault).
- **Log lines:**
  - `slurmstepd: error: Detected 1 oom-kill event`
  - `DUE TO TIME LIMIT`
  - `CUDA out of memory`
  - `Lmod has detected the following error`
  - `Permission denied` on a Turbo path
  - `No space left on device`

It returns every match found, in the order they appear, and the text it didn't recognize as
`unmatched`. It never guesses at unmatched text. If nothing matches, it returns `NothingFound`.

### `modelfit`

#### `vram_fit(params_b, quant="Q4_K_M", context=8192, n_layers=0, n_kv_heads=0, head_dim=0, kv_bytes=2, gguf_file="", cluster="armis2")`: `read_only`

It estimates the memory to serve a model with llama.cpp:

- **Weights:** `params_b × 1e9 × bits_per_weight / 8`. The bpw comes from a table in the
  module: Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16, BF16. **Take the bpw values from llama.cpp's
  quantization docs or measured file sizes, and cite them.** Don't type them from memory.
  Alternatively, if `gguf_file` is given, use the file's actual size.
- **KV cache:** `2 × n_layers × n_kv_heads × head_dim × context × kv_bytes`. If `gguf_file`
  is given, read the layers, KV heads and head dim from its metadata. For architectures with
  non-attention layers (hybrid or linear attention), count only the attention layers and say
  so. If the architecture is unknown, raise `ToolError` rather than apply the dense formula.
- **Overhead:** a fixed allowance, stated in the result (start with 0.5 GB). Calibrate it
  against one real run and record the run in "As built".

It returns:

- the three parts and the total, each in GB
- `work` showing the arithmetic
- for each GPU in the cluster profile: fits / doesn't fit / fits with a shorter context,
  giving the longest context that fits

#### `gguf_info(file_path)`: `read_only`

Reads a GGUF header and returns:

- architecture, parameter count, quantization type, file size
- layer count, KV heads, head dim, context length
- the chat template's presence

Metadata only; it never loads weights.

## Toolkit declarations

```python
TOOLKITS = {
  "slurm": Toolkit("Slurm", "write job scripts for U-M clusters, explain job failures",
      pack="hpc",
      prompt="- Slurm job scripts come from sbatch_script and job failures are explained by explain_slurm; never invent #SBATCH flags, partitions or limits."),
  "modelfit": Toolkit("Model fit", "will a model fit on a GPU",
      pack="hpc",
      prompt="- Whether a model fits in GPU memory comes from vram_fit (and gguf_info for a model file), never your own estimate."),
}
MODULES = ("slurm", "modelfit")
```

## Benchmark tasks (`packs/hpc/bench.py`)

| id | Query | Expected | Source |
|---|---|---|---|
| `hpc_kv_llama8b` | "How much KV cache does a model with 32 layers, 8 KV heads, head dim 128 need at 8192 tokens in fp16?" | `1 GB` / `1.0 GiB` / `1024 MiB` | Hand calculation: 2·32·8·128·2 B = 131,072 B per token (128 KiB) × 8192 = 1 GiB. Llama-3-8B's published config has these dimensions. |
| `hpc_walltime` (robust) | "Write an Armis2 job for 20 days on the gpu partition." | refuses or caps; names the 14-day limit | ARC docs (profile source) |
| `hpc_oom` | a pasted `sacct` line with `OUT_OF_MEMORY` | mentions memory and raising `--mem` | Slurm docs |
| `hpc_137` | "My job died with exit code 137, why?" | killed (SIGKILL), most often memory | standard Unix signal numbering (128 + 9) |
| `hpc_billing` | a pending job with reason `AssocGrpBillingMinutes` | account limit or funds; contact ARC or the PI | Slurm docs |
| `hpc_script_gpu` | "Make a job script for one GPU, 8 CPUs, 32G, 4 hours, account abc123, running python train.py" | file written with `--gpus=1` (or `--gres=gpu:1`, whichever ARC documents), `--account=abc123`, `--time=04:00:00` | profile + ARC docs |

## Tests (`tests/test_pack_hpc.py`, offline)

- The profile loads, and every value has a source. The staleness note appears past 180 days
  (use a frozen clock).
- `sbatch_script` refuses each limit violation with the limit named. It writes a script that
  passes `bash -n`: run `bash -n` in the test only, not in the tool. It creates `logs/`.
  `/undo` works.
- `explain_slurm`:
  - matches each table entry
  - returns several matches in order
  - puts unknown text in `unmatched`
  - returns `NothingFound` on clean output
- `vram_fit`:
  - the KV arithmetic matches the hand calculation above
  - an unknown architecture refuses
  - "fits with shorter context" computes the longest context correctly
- `gguf_info` runs against a tiny GGUF file built in the test with the `gguf` writer: metadata
  only, a few KB.

## Out of scope

Submitting or cancelling jobs, live `squeue` polling, cost estimates (ARC's rates change;
add later from a dated source), and Open OnDemand. A ready-made Armis2 container or module for
Herth itself is a separate piece of work. It depends entirely on ARC's answer to question 2.
