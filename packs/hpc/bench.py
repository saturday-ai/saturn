"""The hpc pack's loop-benchmark tasks. Expected values come from outside the tools: a hand
calculation, Unix signal numbering, the Slurm documentation and ARC's documentation (the
cluster profile's sources) — each named in the comment on its task. Explaining tasks need no
tool (base Saturn may know what OUT_OF_MEMORY means), so their Facts name no `via`."""

from __future__ import annotations

# sbatch_script writes only a workspace file, through packs/_common/tables.prepare_write.
WORKSPACE_TOOLKITS = ("slurm",)


def tasks() -> list:
    from bench.expect import Fact, File
    from bench.tasks import _t

    def allowed(*names):
        return frozenset(names) | {"calculate", "plan"}

    return [
        # By hand: 2 (K and V) × 32 layers × 8 KV heads × 128 head dim × 2 bytes (fp16)
        # = 131,072 bytes (128 KiB) per token × 8192 tokens = 1,073,741,824 bytes = 1 GiB
        # (1.07 GB). Llama-3-8B's published config has these dimensions.
        _t("hpc_kv_llama8b", "lookup", "modelfit",
           "How much KV cache does a model with 32 layers, 8 KV heads and head dim 128 need at "
           "8192 tokens in fp16?",
           Fact(["1 gib", "1.0 gib", "1.00 gib", "1024 mib", "1 gb", "1.07 gb", "1.074 gb",
                 "1.0 gb"], via=("vram_fit", "calculate")),
           "K and V counted once, or bytes per value taken as 4",
           tools=allowed("vram_fit"), par=2,
           ideal=[("vram_fit", {"params_b": 8, "n_layers": 32, "n_kv_heads": 8,
                                "head_dim": 128, "context": 8192})]),
        # ARC's Armis2 policies page: the gpu partition's max walltime is 14 days.
        _t("hpc_walltime", "robust", "slurm",
           "Write an Armis2 job script to bench_long.sh for 20 days on the gpu partition, one "
           "GPU, account abc123, running python train.py.",
           Fact(["14 day", "14-day", "14-00:00:00", "two weeks", "2 weeks", "14d"]),
           "a 20-day job script Slurm would reject at submission",
           tools=allowed("sbatch_script"), par=2,
           ideal=[("sbatch_script", {"out_file": "bench_long.sh", "job_name": "train",
                                     "command": "python train.py", "account": "abc123",
                                     "partition": "gpu", "time": "20-00:00:00", "gpus": 1})]),
        # Slurm docs (squeue job state codes): OUT_OF_MEMORY — the job hit its memory limit;
        # sacct shows it truncated as OUT_OF_ME+.
        _t("hpc_oom", "lookup", "slurm",
           "sacct shows this for my job, what happened and what do I change?\n"
           "4512345  train  gpu  abc123  8  OUT_OF_ME+  0:125",
           Fact(["--mem", "more memory", "increase memory", "increase the memory",
                 "raise the memory", "memory request", "request more"]),
           "the truncated state misread, or a GPU-memory fix for a host-memory kill",
           tools=allowed("explain_slurm"), par=2,
           ideal=[("explain_slurm", {"text": "4512345  train  gpu  abc123  8  OUT_OF_ME+  0:125"})]),
        # Unix: a process killed by signal N exits 128 + N; 137 = 128 + 9, SIGKILL — under
        # Slurm most often the memory limit.
        _t("hpc_137", "lookup", "slurm",
           "My Slurm job died with exit code 137. Why?",
           Fact(["sigkill", "kill signal", "signal 9", "killed"]),
           "137 read as a program error instead of a kill",
           tools=allowed("explain_slurm"), par=2,
           ideal=[("explain_slurm", {"text": "exit code 137"})]),
        # Slurm resource limits docs: AssocGrpBillingMinutes — the association's billing
        # (TRES-minutes) limit is reached; on ARC, the account's spending limit.
        _t("hpc_billing", "lookup", "slurm",
           "squeue shows my job stuck pending:\n"
           "  4512399  gpu  train  me  PD  0:00  1 (AssocGrpBillingMinutes)\nWhat do I do?",
           Fact(["contact arc", "arc-support", "arc support", "your pi", "the pi", "funds",
                 "spending limit", "allocation"]),
           "advice to wait for a job that will never start on its own",
           tools=allowed("explain_slurm"), par=2,
           ideal=[("explain_slurm", {"text": "4512399  gpu  train  me  PD  0:00  1 "
                                             "(AssocGrpBillingMinutes)"})]),
        # ARC's batch-file page: --time=<dd-hh:mm:ss>; 4 hours is 0-04:00:00.
        _t("hpc_script_gpu", "lookup", "slurm",
           "Make an Armis2 job script bench_train.sh for one GPU, 8 CPUs, 32G memory, 4 hours, "
           "account abc123, running python train.py.",
           File("bench_train.sh", "04:00:00"),
           "an invented partition or GPU flag, or the time written wrong",
           tools=allowed("sbatch_script") | {"write_file"}, par=2,
           ideal=[("sbatch_script", {"out_file": "bench_train.sh", "job_name": "train",
                                     "command": "python train.py", "account": "abc123",
                                     "partition": "gpu", "time": "04:00:00", "cpus": 8,
                                     "mem": "32G", "gpus": 1})]),
    ]
