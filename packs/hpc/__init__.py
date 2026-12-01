"""
The hpc pack — running work and local models on U-M's clusters (Armis2, Great Lakes).

Researchers new to Slurm lose days to job scripts and cryptic failures, and a small model
happily invents #SBATCH flags and partition names. This pack writes job scripts checked
against a cluster profile (packs/hpc/clusters/*.yaml — every value with its source URL and
the date it was checked), explains failures from a fixed table (slurm_codes.py), and answers
"which model fits on which GPU" with arithmetic it shows.

The pack never submits a job or runs a command: no subprocess, no network. Submitting stays
the user's job, or base Saturn's run_shell behind the gate.

Toolkits:
  slurm     sbatch_script, explain_slurm
  modelfit  vram_fit, gguf_info (gguf_info and vram_fit's gguf_file need `gguf`)

Turn one on with `/tools on slurm`. Install with `pip install 'saturn-agent[hpc]'`.
"""

from tools.toolspec import Toolkit

TOOLKITS = {
    "slurm": Toolkit(
        "Slurm", "write job scripts for U-M clusters, explain job failures",
        pack="hpc",
        prompt=("- Slurm job scripts come from sbatch_script and job failures are explained "
                "by explain_slurm; never invent #SBATCH flags, partitions or limits."),
    ),
    "modelfit": Toolkit(
        "Model fit", "will a model fit on a GPU",
        pack="hpc",
        prompt=("- Whether a model fits in GPU memory comes from vram_fit (and gguf_info for "
                "a model file), never your own estimate."),
    ),
}

MODULES = ("slurm", "modelfit")
