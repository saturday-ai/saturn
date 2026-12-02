# `hpc` pack — job scripts, job failures and model fit on U-M clusters (2026-12-01)

For ARC (Armis2, U-M's HIPAA-aligned cluster, and Great Lakes). Built from
`MDS/04-hpc-pack.md` on the pack seam.

## Why

Researchers new to Slurm lose days to job scripts and cryptic failures, and a small model
invents `#SBATCH` flags and partition names. "Which model fits on which GPU" has to be
answered for every client the same way every time. The pack never submits a job or runs a
command: no subprocess, no network; submitting stays the user's, or `run_shell` behind the gate.

## Toolkits (off until `/tools on <key>`; `pip install 'saturn-agent[hpc]'`)

| Toolkit | Tools | Risk |
|---|---|---|
| `slurm` | `sbatch_script`, `explain_slurm` | side_effecting, read_only |
| `modelfit` | `vram_fit`, `gguf_info` | read_only |

- **Cluster profiles** `packs/hpc/clusters/{armis2,greatlakes}.yaml` — every value
  `{value, source}`, the sources ARC's documentation pages, `checked: 2026-12-01`; a profile
  older than 180 days adds a "profile last checked" note to every result.
- **`sbatch_script`** — checks partition, `--time` (minutes, MM:SS, HH:MM:SS, D-HH[:MM[:SS]])
  against the partition maximum, GPUs only on a GPU partition and within a node, CPUs and
  memory within a node (and Great Lakes debug's per-job limits), a non-empty, well-formed
  account, module and email. Every refusal names the limit and its source URL. Writes
  `#!/bin/bash`, the `#SBATCH` lines, `module load`s, `set -euo pipefail`, start/end/host
  `echo`s and the command; logs to `logs/%x-%j.out/.err` (the folder is made). Returns the
  script, one line per flag and `cd <folder> && sbatch <file>` as text.
- **`explain_slurm(text)`** — a fixed table (`packs/hpc/slurm_codes.py`): states
  (OUT_OF_MEMORY, also sacct's `OUT_OF_ME+`; TIMEOUT; FAILED; NODE_FAIL; CANCELLED;
  PREEMPTED), pending reasons (Resources, Priority, Dependency, DependencyNeverSatisfied,
  ReqNodeNotAvail, QOSMaxGRESPerUser, AssocGrpCPULimit, AssocGrpBillingMinutes,
  InvalidAccount), exit codes 0, 1, 2, 126, 127, 137, 139, and log lines (oom-kill, time
  limit, CUDA OOM, Lmod, Turbo permission, disk full) — each with meaning, cause, fix, source.
  Matches in order; unknown lines come back `unmatched`; nothing known is `NothingFound`.
- **`vram_fit`** — weights (params × bpw / 8, or the GGUF's size) + KV (2 × attention layers
  × KV heads × head dim × context × bytes) + 0.5 GiB, in GiB with the arithmetic; per GPU in
  the profile: fits / fits with a shorter context (the longest, a multiple of 256) / does not.
- **`gguf_info`** — the header only: architecture, parameters, quantization, size, layers,
  KV heads, head dim, context, chat template.

## As built

- **Profiles, from ARC's pages read 2026-12-01** (configuration, policies, defaults, the
  batch-file page). Armis2: standard / gpu / largemem 14 days, debug 4 h; gpu = 3× V100 16 GB
  per node, 40 cores, 184.3 GB; standard 24 cores, 122.8 GB; largemem 56 cores, 1542 GB.
  Great Lakes: standard, largemem, gpu (V100 16 GB), spgpu (8× A40 48 GB), gpu_mig40 (A100
  40 GB MIG), debug (4 h, 8 CPUs, 40 GB per job), standard-oc. GPU request: `--gres=gpu:N`,
  the first form ARC's batch page lists (it also lists `--gpus=N`).
- **Left out as unconfirmed** (listed in each profile's `unconfirmed`): which Armis2
  partition holds the Titan V and RTX6000 nodes (the page gives the Titan V as both 12 and
  80 GB), per-job limits, and the walltimes of gpu_mig40, viz and gpu-rtx6000. Update from
  ARC's reply and cite it.
- **Bits per weight** from llama.cpp's `tools/quantize/README.md` (measured on
  Llama-3.1-8B, block scales included): Q4_K_M 4.8944, Q5_K_M 5.7036, Q6_K 6.5633, Q8_0
  8.5008, F16 16.0005. BF16 has no row; it stores 16 bits per weight and uses F16's figure.
- **Hybrid models**: from a GGUF, a per-layer `head_count_kv` array (0 = no KV cache) or a
  `full_attention_interval` key gives the attention layers; a known dense architecture uses
  every layer; any other architecture is refused rather than given the dense formula.
- **The 0.5 GiB overhead is not yet calibrated** against a real run: do that on the first
  Armis2 job and record it here.
- `gguf` is an optional import: without it the pack loads and `vram_fit` works from numbers;
  a GGUF read says how to install it.
- `explain_slurm` reads an exit code only after "exit code", `ExitCode=`, `COMPLETED` or
  `FAILED`, and not when the signal half of `code:signal` is set — so `OUT_OF_ME+ 0:125` is
  not also reported as a successful exit.
- The bench approver's yes covers `sbatch_script` (`WORKSPACE_TOOLKITS = ("slurm",)`).

## Measured

_Pending: `--toolkit slurm,modelfit`, with and without `--on`, qwen3.5:4b, 3 runs a side._

## Out of scope

Submitting or cancelling jobs, live polling, cost estimates, Open OnDemand, a ready-made
Armis2 container for Saturn (depends on ARC's answer about containers).
