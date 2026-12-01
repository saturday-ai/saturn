"""
The fixed table explain_slurm matches against: job states, pending reasons, exit codes and log
lines, each with a plain meaning, a likely cause, a fix and a source. Nothing outside this
table is explained — text it does not recognise is returned as `unmatched`, never guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SQUEUE_STATES = "https://slurm.schedmd.com/squeue.html#SECTION_JOB-STATE-CODES"
SQUEUE_REASONS = "https://slurm.schedmd.com/squeue.html#SECTION_JOB-REASON-CODES"
RESOURCE_LIMITS = "https://slurm.schedmd.com/resource_limits.html"
EXIT_CODES = "https://slurm.schedmd.com/job_exit_code.html"
BASH_EXIT = "https://www.gnu.org/software/bash/manual/html_node/Exit-Status.html"
SIGNALS = "https://man7.org/linux/man-pages/man7/signal.7.html"
LMOD = "https://lmod.readthedocs.io/en/latest/010_user.html"
PYTORCH_CUDA = "https://pytorch.org/docs/stable/notes/cuda.html#memory-management"
ARC_BATCH = "https://documentation.its.umich.edu/node/5078"
ARMIS2_POLICIES = "https://documentation.its.umich.edu/arc-hpc/armis2/policies"


@dataclass(frozen=True)
class Code:
    id: str
    kind: str          # state | reason | exit | log
    pattern: str
    meaning: str
    cause: str
    fix: str
    source: str


def _state(name: str, alt: str = "") -> str:
    # sacct truncates a long state to 10 characters with a "+" (OUT_OF_ME+)
    trunc = re.escape(name[:9]) + r"\+" if len(name) > 10 else ""
    parts = [rf"\b{re.escape(name)}\b"] + ([trunc] if trunc else []) + ([alt] if alt else [])
    return "|".join(parts)


def _reason(name: str) -> str:
    # squeue's "(Resources)", scontrol's "Reason=Resources", or alone at the end of a line (the
    # last column of sacct / squeue output) — never the word inside a sentence
    n = re.escape(name)
    return rf"\({n}\)|Reason={n}\b|(?:^|(?<=\s)){n}[ \t]*$"


TABLE: "tuple[Code, ...]" = (
    # ── job states ──
    Code("OUT_OF_MEMORY", "state", _state("OUT_OF_MEMORY"),
         "The job used more memory than it asked for, and Slurm killed it.",
         "--mem (or --mem-per-cpu × CPUs) set below what the program needs.",
         "Raise --mem; `seff <jobid>` shows the peak memory the job reached.",
         SQUEUE_STATES),
    Code("TIMEOUT", "state", _state("TIMEOUT"),
         "The job reached its time limit (--time) and was stopped.",
         "--time shorter than the work takes, or the program stalled.",
         "Raise --time (within the partition's maximum), or checkpoint and resume.",
         SQUEUE_STATES),
    Code("FAILED", "state", _state("FAILED"),
         "The job ended with a non-zero exit code.",
         "The program itself failed: its exit code and the .err log say why.",
         "Read the end of the job's .err file; the exit code is explained below if known.",
         SQUEUE_STATES),
    Code("NODE_FAIL", "state", _state("NODE_FAIL"),
         "The node running the job failed.",
         "A hardware or system problem, not the job.",
         "Resubmit; if it repeats, tell ARC (arc-support@umich.edu) the job id.",
         SQUEUE_STATES),
    Code("CANCELLED", "state", _state("CANCELLED"),
         "The job was cancelled — by the user, an administrator, or a dependency.",
         "`scancel`, or an administrator; `CANCELLED by <uid>` names who.",
         "If you did not cancel it, check the uid in the state and ask ARC.",
         SQUEUE_STATES),
    Code("PREEMPTED", "state", _state("PREEMPTED"),
         "The job was stopped to make room for a higher-priority job.",
         "A preemptable partition or QOS.",
         "Resubmit, or use a partition that is not preemptable; checkpoint long work.",
         SQUEUE_STATES),
    # ── pending reasons ──
    Code("Resources", "reason", _reason("Resources"),
         "Pending: the job is waiting for the CPUs, memory or GPUs it asked for to come free.",
         "The cluster is busy, or the request is large.",
         "Wait; a smaller request (fewer GPUs, less memory, shorter --time) starts sooner.",
         SQUEUE_REASONS),
    Code("Priority", "reason", _reason("Priority"),
         "Pending: higher-priority jobs are ahead in the queue.",
         "Fair-share: other jobs rank above this one.",
         "Wait; `sprio -j <jobid>` shows the job's priority factors.",
         SQUEUE_REASONS),
    Code("Dependency", "reason", _reason("Dependency"),
         "Pending: the job waits for another job it depends on (--dependency) to finish.",
         "A --dependency that has not been satisfied yet.",
         "Wait for the other job; `squeue -j <jobid> -o %E` shows the dependency.",
         SQUEUE_REASONS),
    Code("DependencyNeverSatisfied", "reason", _reason("DependencyNeverSatisfied"),
         "Pending forever: the job it depends on ended in a way the dependency rules out.",
         "e.g. --dependency=afterok on a job that failed.",
         "Cancel this job (`scancel <jobid>`), fix the first job, resubmit both.",
         SQUEUE_REASONS),
    Code("ReqNodeNotAvail", "reason", _reason("ReqNodeNotAvail"),
         "Pending: a node the job needs is unavailable — down, drained, or reserved for "
         "maintenance.",
         "Often a maintenance reservation: a job whose --time runs into it cannot start.",
         "Shorten --time to end before the maintenance window, or wait for it to pass.",
         SQUEUE_REASONS),
    Code("QOSMaxGRESPerUser", "reason", _reason("QOSMaxGRESPerUser"),
         "Pending: you already have the most GPUs (or other GRES) your QOS allows running.",
         "Your other running jobs hold the per-user GPU limit.",
         "Wait for your running GPU jobs to finish, or ask for fewer GPUs per job.",
         RESOURCE_LIMITS),
    Code("AssocGrpCPULimit", "reason", _reason("AssocGrpCPULimit"),
         "Pending: the account's group already runs as many CPUs as its limit allows.",
         "Jobs on the same account (yours or your group's) hold the account's CPU limit.",
         "Wait for the account's running jobs to finish; the PI can ask ARC about the limit.",
         RESOURCE_LIMITS),
    Code("AssocGrpBillingMinutes", "reason", _reason("AssocGrpBillingMinutes"),
         "Pending: the account has reached its billing (spending) limit.",
         "The account's allocation or funds are used up, or its limit is set too low.",
         "Contact ARC (arc-support@umich.edu) or the account's PI to add funds or raise the "
         "limit; waiting will not start it.",
         RESOURCE_LIMITS),
    Code("InvalidAccount", "reason", _reason("InvalidAccount"),
         "Pending: the --account given is not one you may use on this cluster.",
         "A misspelt account, or one you are not a member of (an Armis2 account is not a "
         "Great Lakes account).",
         "Use an account listed by `sacctmgr show assoc user=$USER format=account`; "
         "cancel and resubmit.",
         SQUEUE_REASONS),
    # ── log lines ──
    Code("oom-kill", "log", r"Detected \d+ oom[-_ ]kill event",
         "The kernel killed a process in the job for using more memory than it was allowed.",
         "--mem set below the program's peak memory.",
         "Raise --mem; `seff <jobid>` shows the peak.",
         EXIT_CODES),
    Code("time-limit", "log", r"DUE TO TIME LIMIT",
         "Slurm cancelled the job because it reached its --time.",
         "--time shorter than the work takes.",
         "Raise --time (within the partition's maximum), or checkpoint and resume.",
         SQUEUE_STATES),
    Code("cuda-oom", "log", r"CUDA out of memory|CUDA error: out of memory",
         "The GPU ran out of memory — this is GPU memory, not the --mem Slurm gives.",
         "A model, batch or context too large for the GPU.",
         "Reduce the batch size or context, use a smaller or more quantised model "
         "(vram_fit), or ask for a GPU with more memory.",
         PYTORCH_CUDA),
    Code("lmod", "log", r"Lmod has detected the following error",
         "A `module load` failed: the module name or version does not exist, or needs "
         "another module loaded first.",
         "A misspelt module, or a dependency module not loaded.",
         "Run `module spider <name>` on a login node to see how to load it.",
         LMOD),
    Code("permission-turbo", "log", r"/nfs/turbo/\S*:?\s*Permission denied|"
                                    r"Permission denied[^\n]*/nfs/turbo/",
         "The job could not read or write a Turbo storage path.",
         "Your user or group has no access to that Turbo volume, or it is not mounted on "
         "this cluster.",
         "Check the path's permissions (`ls -ld`) and that the volume is mounted here; ask the "
         "volume's owner or ARC.",
         ARMIS2_POLICIES),
    Code("no-space", "log", r"No space left on device|Disk quota exceeded",
         "A write failed because the disk or your quota is full.",
         "/home or /scratch quota reached, or a full /tmp on the node.",
         "Free space (`du -sh *` finds what is large) or write to /scratch.",
         ARMIS2_POLICIES),
)

# exit codes: matched where a line reports one — "exit code 137", "ExitCode=137:0", or sacct's
# "FAILED 1:0" / "COMPLETED 0:0" (code:signal). After a kill state (OUT_OF_MEMORY, TIMEOUT,
# CANCELLED…) the code says nothing the state does not, and a non-zero signal part means the
# job was signalled, so neither is read as an exit code.
EXIT_TABLE: "dict[int, Code]" = {
    0: Code("exit 0", "exit", "", "Success: the program finished normally.", "—", "—",
            BASH_EXIT),
    1: Code("exit 1", "exit", "", "A general error reported by the program.",
            "The program failed: its own message in the .err log says why.",
            "Read the end of the .err file.", BASH_EXIT),
    2: Code("exit 2", "exit", "", "Misuse: a wrong command-line argument or shell syntax.",
            "A bad flag or argument to the program or a shell built-in.",
            "Check the command line in the script.", BASH_EXIT),
    126: Code("exit 126", "exit", "", "The command was found but could not be executed.",
              "The file is not executable or is the wrong kind of file.",
              "`chmod +x` the script, or run it through its interpreter (`bash x.sh`, "
              "`python x.py`).", BASH_EXIT),
    127: Code("exit 127", "exit", "", "Command not found.",
              "Often a missing `module load`, so the program is not on PATH; or a typo.",
              "Add the `module load` the program needs (`module spider <name>`).", BASH_EXIT),
    137: Code("exit 137", "exit", "", "Killed with SIGKILL (128 + 9).",
              "Most often the job ran out of memory; also a time limit or scancel.",
              "Check for OUT_OF_MEMORY / oom-kill (`seff <jobid>`) and raise --mem.",
              SIGNALS),
    139: Code("exit 139", "exit", "", "Segmentation fault (128 + 11, SIGSEGV).",
              "A crash inside the program: a bug, a bad library, or a stack overflow.",
              "Check that the modules match what the program was built with; try `ulimit -s "
              "unlimited`; report the crash to the program's authors.", SIGNALS),
}
EXIT_RE = re.compile(
    r"(?:\bexit(?:ed)?(?:\s+with)?(?:\s+(?:code|status))?\s*[:=]?\s*"
    r"|\bExitCode\s*[=:]\s*"
    r"|\b(?:COMPLETED|FAILED)\s+)"
    r"(\d{1,3})(?::(\d+))?\b", re.IGNORECASE)
