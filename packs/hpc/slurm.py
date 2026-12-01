"""
Slurm — job scripts checked against a cluster profile, and failures explained from a table.

sbatch_script writes a script; it never submits one (the submit command comes back as text).
explain_slurm reads pasted squeue / sacct / seff output or a log's tail and matches it
against packs/hpc/slurm_codes.py; what the table does not cover comes back `unmatched`.
"""

from __future__ import annotations

import re

from packs._common import tables
from packs.hpc import clusters, slurm_codes
from tools.toolspec import NothingFound, ToolError, register_tool

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MODULE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+/-]*$")
_EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
SLURM_TIME = "https://slurm.schedmd.com/sbatch.html#OPT_time"


# ── time and memory ──────────────────────────────────────────────────────────────────────────

def parse_time(text) -> int:
    """Seconds in a Slurm --time: minutes, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS
    (the sbatch man page's formats)."""
    t = str(text or "").strip()
    m = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", t)
    if not m or not t:
        raise ToolError(f"time {t!r} is not a Slurm time: use D-HH:MM:SS, HH:MM:SS or minutes "
                        f"(e.g. '04:00:00', '2-00:00:00', '90') — {SLURM_TIME}")
    d, a, b, c = m.groups()
    if d is not None:                                  # D-HH[:MM[:SS]]
        secs = int(d) * 86400 + int(a) * 3600 + int(b or 0) * 60 + int(c or 0)
    elif c is not None:                                # HH:MM:SS
        secs = int(a) * 3600 + int(b) * 60 + int(c)
    elif b is not None:                                # MM:SS
        secs = int(a) * 60 + int(b)
    else:                                              # minutes
        secs = int(a) * 60
    if secs <= 0:
        raise ToolError("time must be more than zero")
    return secs


def fmt_time(secs: int) -> str:
    d, r = divmod(int(secs), 86400)
    h, r = divmod(r, 3600)
    m, s = divmod(r, 60)
    return f"{d}-{h:02d}:{m:02d}:{s:02d}"


def _human_time(secs: int) -> str:
    d, r = divmod(int(secs), 86400)
    h = r // 3600
    return " ".join(x for x in (f"{d} day{'s' * (d != 1)}" if d else "",
                                f"{h} hour{'s' * (h != 1)}" if h else "") if x) or fmt_time(secs)


_UNITS = {"k": 1 / 1024, "m": 1, "g": 1024, "t": 1024 * 1024}


def parse_mem(text) -> float:
    """MiB in a Slurm --mem ("4G", "4000M", "4GB", "1.5T"; a bare number is MB, as Slurm
    reads it)."""
    t = str(text or "").strip().lower().replace(" ", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([kmgt]?)b?", t)
    if not m:
        raise ToolError(f"mem {text!r} is not a Slurm memory size: use e.g. '4G', '500M', '1.5T'")
    mib = float(m.group(1)) * _UNITS[m.group(2) or "m"]
    if mib <= 0:
        raise ToolError("mem must be more than zero")
    return mib


def _mem_flag(mib: float) -> str:
    return f"{int(mib // 1024)}G" if mib >= 1024 and mib % 1024 == 0 else f"{int(round(mib))}M"


# ── sbatch_script ────────────────────────────────────────────────────────────────────────────

def _limit(profile, part_name, part, key, what) -> "tuple[object, str]":
    entry = part.get(key)
    return clusters.value(entry), (f"{profile['name']} {part_name} {what}, from "
                                   f"{clusters.source(profile, entry)} (checked "
                                   f"{profile.get('checked')})")


@register_tool("side_effecting")
def sbatch_script(out_file: str, job_name: str, command: str, account: str,
                  cluster: str = "armis2", partition: str = "standard",
                  time: str = "01:00:00", cpus: int = 1, mem: str = "4G", gpus: int = 0,
                  modules: str = "", email: str = "") -> dict:
    """Writes a Slurm batch script to out_file for a U-M cluster ("armis2" or "greatlakes"),
    checked against the cluster's profile: the partition exists, time (D-HH:MM:SS, HH:MM:SS or
    minutes) is within the partition's maximum, GPUs only on a GPU partition, cpus and mem
    within a node, account given. A violation is refused, naming the limit and its source.
    modules: space- or comma-separated `module load` names. Output and errors go to
    logs/<job>-<id>.out/.err (the logs folder is made). Returns the script, what each #SBATCH
    line does, and the command to submit it — as text: this tool never submits."""
    profile = clusters.load(cluster)
    parts = profile.get("partitions", {})
    pname = str(partition or "").strip()
    if pname not in parts:
        raise ToolError(f"{profile['name']} has no partition {pname!r}; its partitions are "
                        f"{', '.join(parts)} (from {', '.join(profile['sources'].values())})")
    part = parts[pname]
    if not _NAME.match(str(job_name or "")):
        raise ToolError("job_name must be letters, digits, '.', '_' or '-' (no spaces), up to "
                        "64 characters")
    acct = str(account or "").strip()
    if not acct:
        req, why = _limit(profile, "jobs", profile, "requires_account", "need --account")
        raise ToolError(f"account is required: {why}. Ask the user for their Slurm account "
                        "(the one that pays for the work).")
    if not _NAME.match(acct):
        raise ToolError(f"account {acct!r} is not a Slurm account name (letters, digits, . _ -)")
    if not str(command or "").strip() or "\0" in str(command):
        raise ToolError("command is empty: give the command the job runs, e.g. 'python train.py'")

    secs = parse_time(time)
    max_t, why = _limit(profile, pname, part, "max_walltime", "max walltime")
    notes = []
    if max_t is not None:
        if secs > parse_time(max_t):
            raise ToolError(f"time {fmt_time(secs)} ({_human_time(secs)}) is over the {pname} "
                            f"partition's maximum of {max_t} ({_human_time(parse_time(max_t))}) "
                            f"— {why}. Ask for at most that, or split the work into shorter "
                            "jobs that checkpoint.")
    else:
        notes.append(f"the profile has no confirmed max walltime for {pname}: check it before "
                     "submitting")

    try:
        cpus, gpus = int(cpus), int(gpus)
    except (TypeError, ValueError):
        raise ToolError("cpus and gpus must be whole numbers") from None
    if cpus < 1 or gpus < 0:
        raise ToolError("cpus must be 1 or more and gpus 0 or more")
    gpu_type, why_g = _limit(profile, pname, part, "gpu_type", "GPU type")
    if gpus > 0 and not gpu_type:
        gpu_parts = [k for k, v in parts.items() if clusters.value(v.get("gpu_type"))]
        raise ToolError(f"gpus={gpus} on {pname}, which has no GPUs; on {profile['name']} the "
                        f"GPU partitions are {', '.join(gpu_parts)}")
    only, why_o = _limit(profile, pname, part, "gpu_jobs_only", "is for GPU jobs only")
    if gpus == 0 and only:
        raise ToolError(f"the {pname} partition is for GPU jobs only ({why_o}): ask for gpus, or "
                        "use the standard partition")
    per_node, why_n = _limit(profile, pname, part, "gpus_per_node", "GPUs per node")
    if per_node is not None and gpus > int(per_node):
        raise ToolError(f"gpus={gpus} is more than the {per_node} GPUs on one {pname} node — "
                        f"{why_n}")
    for key, what in (("cpus_per_node", "CPUs per node"), ("max_cpus_per_job", "CPUs per job")):
        cap, why_c = _limit(profile, pname, part, key, what)
        if cap is not None and cpus > int(cap):
            raise ToolError(f"cpus={cpus} is more than the {cap} {what} on {pname} — {why_c}")
    mib = parse_mem(mem)
    for key, what in (("mem_per_node", "memory per node"), ("max_mem_per_job", "memory per job")):
        cap, why_m = _limit(profile, pname, part, key, what)
        if cap is not None and mib > parse_mem(cap):
            raise ToolError(f"mem={mem} is more than the {cap} {what} on {pname} — {why_m}")
    mods = [m for m in re.split(r"[\s,]+", str(modules or "")) if m]
    bad = [m for m in mods if not _MODULE.match(m)]
    if bad:
        raise ToolError(f"module name(s) {bad} are not module names (letters, digits, . _ + / -)")
    mail = str(email or "").strip()
    if mail and not _EMAIL.match(mail):
        raise ToolError(f"email {mail!r} is not an email address")

    lines = [("--job-name=" + job_name, "the job's name in squeue and in the log file names"),
             ("--account=" + acct, "the Slurm account billed for the job"),
             ("--partition=" + pname, f"the {pname} partition"
              + (f" ({gpu_type} GPUs)" if gpu_type else "")),
             ("--time=" + fmt_time(secs), f"the wall-clock limit, {_human_time(secs)}"
              + (f" (the partition allows up to {max_t})" if max_t else "")),
             ("--nodes=1", "one node"),
             ("--ntasks=1", "one task (process)"),
             (f"--cpus-per-task={cpus}", f"{cpus} CPU core(s) for that task"),
             (f"--mem={_mem_flag(mib)}", "memory for the whole job on its node; over it, Slurm "
                                         "kills the job (OUT_OF_MEMORY)")]
    if gpus:
        flag = str(clusters.value(profile.get("gpu_request"), "--gres=gpu:{n}")).format(n=gpus)
        lines.append((flag, f"{gpus} GPU(s) — the form ARC documents ("
                            f"{clusters.source(profile, profile.get('gpu_request'))})"))
    lines += [("--output=logs/%x-%j.out", "standard output: logs/<job name>-<job id>.out"),
              ("--error=logs/%x-%j.err", "standard error: logs/<job name>-<job id>.err")]
    if mail:
        lines += [("--mail-user=" + mail, "where Slurm emails"),
                  ("--mail-type=BEGIN,END,FAIL", "email when the job starts, ends or fails")]

    script = ["#!/bin/bash"] + [f"#SBATCH {flag}" for flag, _ in lines] + [""]
    script += [f"module load {m}" for m in mods] + ([""] if mods else [])
    script += ["set -euo pipefail", "",
               'echo "start: $(date) on $(hostname) (job ${SLURM_JOB_ID:-none})"', "",
               str(command).strip(), "",
               'echo "end: $(date)"', ""]
    text = "\n".join(script)

    target = tables.prepare_write(out_file, "sbatch_script")
    target.write_text(text, encoding="utf-8")
    (target.parent / "logs").mkdir(exist_ok=True)
    tables.finish_write(target, "sbatch_script")
    folder = tables.shown_path(target.parent)
    out = {"file": tables.shown_path(target), "script": text,
           "flags": [f"#SBATCH {flag}  — {why}" for flag, why in lines],
           "submit": f"cd {folder} && sbatch {target.name}" if folder not in ("", ".")
                     else f"sbatch {target.name}",
           "note": "Not submitted. Submit from the script's folder (logs/ is there); "
                   "`squeue -u $USER` shows it, explain_slurm explains a failure."}
    stale = clusters.stale_note(profile)
    notes += [stale] if stale else []
    notes += [clusters.value(n) for n in profile.get("notes", [])]
    if notes:
        out["notes"] = notes
    return out


# ── explain_slurm ────────────────────────────────────────────────────────────────────────────

_COMPILED = [(c, re.compile(c.pattern, re.MULTILINE)) for c in slurm_codes.TABLE]
_STRUCTURE = re.compile(r"^[\s\-=+|]*$|^\s*(?:JobID|JOBID|JobName)\b", re.IGNORECASE)


def _entry(c: "slurm_codes.Code", found: str) -> dict:
    return {"found": found, "kind": c.kind, "meaning": c.meaning, "likely_cause": c.cause,
            "fix": c.fix, "source": c.source}


@register_tool("read_only")
def explain_slurm(text: str) -> dict:
    """Explains Slurm output the user pasted (or run_shell returned): squeue, sacct or seff
    lines, or the tail of a job's .err log. Matches job states (OUT_OF_MEMORY, TIMEOUT, FAILED,
    NODE_FAIL, CANCELLED, PREEMPTED), pending reasons (Resources, Priority, Dependency,
    ReqNodeNotAvail, QOSMaxGRESPerUser, AssocGrpCPULimit, AssocGrpBillingMinutes,
    InvalidAccount), exit codes (0, 1, 2, 126, 127, 137, 139) and known log lines against a
    fixed table: each match with its meaning, likely cause, fix and source, in the order they
    appear. Lines it does not recognise come back as `unmatched` — never guessed at."""
    raw = str(text or "")
    hits: "list[tuple[int, str, dict]]" = []
    covered: "list[tuple[int, int]]" = []
    for code, rx in _COMPILED:
        for m in rx.finditer(raw):
            hits.append((m.start(), code.id, _entry(code, m.group(0).strip(" ()"))))
            covered.append(m.span())
    for m in slurm_codes.EXIT_RE.finditer(raw):
        if m.group(2) and int(m.group(2)) != 0:      # code:signal with a signal: not an exit
            continue
        n = int(m.group(1))
        c = slurm_codes.EXIT_TABLE.get(n)
        if c is not None:
            hits.append((m.start(1), c.id, _entry(c, m.group(0).strip())))
            covered.append(m.span())
    seen, matches = set(), []
    for _pos, cid, entry in sorted(hits, key=lambda h: h[0]):
        if cid not in seen:
            seen.add(cid)
            matches.append(entry)
    unmatched, at = [], 0
    for line in raw.splitlines(keepends=True):
        start, end = at, at + len(line)
        at = end
        body = line.strip()
        if not body or _STRUCTURE.match(body):
            continue
        if not any(s < end and e > start for s, e in covered):
            unmatched.append(body[:200])
    if not matches:
        return NothingFound("No Slurm job state, pending reason, known exit code or known "
                            "error line in that text, so there is nothing to explain from the "
                            "table. Paste the job's `sacct -j <jobid>` line or the end of its "
                            ".err log.")
    out = {"matches": matches}
    if unmatched:
        out["unmatched"] = unmatched[:20]
        out["unmatched_note"] = "lines the table does not cover — not explained"
    return out
