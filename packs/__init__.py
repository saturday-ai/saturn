"""
Packs — swappable domain blocks on top of base Saturn.

A pack is a folder here (`packs/<name>/`) that tailors the same base agent to one kind of
user — a bio or chem lab, say — without touching the engine. Its `__init__.py` declares:

  TOOLKITS  {key: toolspec.Toolkit(..., pack=<name>, prompt=<one prompt line>)}
  MODULES   the tool modules to import, in order — a module's tools register under the
            toolkit of its own name (packs/biochem/labmath.py -> "labmath"), as in tools/

and optionally a `bench` module with `tasks()`: the pack's loop-benchmark tasks
(bench/tasks.py appends them), and `FIXTURES` ({file name: text or bytes}): the files those
tasks read, planted in the benchmark's workspace beside the base suite's (bench_fixtures), and
`WORKSPACE_TOOLKITS`: the pack's own toolkits whose gated tools only write files in the
workspace, through packs/_common/tables.prepare_write — the benchmark approves those like
`files` (bench_workspace_toolkits). Its third-party dependencies are the pack's extra in
pyproject.toml (`pip install 'saturn-agent[<name>]'`).

What a pack gets from base Saturn, unchanged: the gate (its tools declare a risk tier like any
tool), the trace, /tools (a pack toolkit is OFF until `/tools on <key>`, see
tools/registry.toolkit_on), and the system prompt (its `prompt` line joins it only while the
toolkit is on — core/messages.agent_sys_text). A pack whose dependencies are not installed
does not load and says so in the startup report (problems()); base Saturn runs as before.
"""

from __future__ import annotations

import importlib

# The packs this build ships, in the order /tools lists their toolkits.
PACKS = ("biochem", "stats", "hpc", "clinical", "survey", "neuro")

_loaded: list[str] = []
_problems: list[str] = []


def load() -> None:
    """Add every pack's toolkits and import its tool modules (tools/registry calls this once,
    after the base tools). A pack missing a dependency is taken back out whole — no toolkit
    left behind without its tools — and reported."""
    from tools.toolspec import TOOLKITS, add_toolkit

    for name in PACKS:
        if name in _loaded:
            continue
        pack = importlib.import_module(f"{__name__}.{name}")
        for key, kit in pack.TOOLKITS.items():
            if key in TOOLKITS:
                raise ValueError(f"pack {name}: toolkit {key!r} already exists")
            add_toolkit(key, kit)
        try:
            for module in pack.MODULES:
                importlib.import_module(f"{__name__}.{name}.{module}")
        except ImportError as exc:
            for key in pack.TOOLKITS:
                TOOLKITS.pop(key, None)
            _problems.append(f"the {name} pack did not load ({exc.name or exc} is not "
                             f"installed): pip install 'saturn-agent[{name}]'")
            continue
        _loaded.append(name)


def loaded() -> list[str]:
    return list(_loaded)


def problems() -> list[str]:
    return list(_problems)


def bench_tasks() -> list:
    """Every loaded pack's loop-benchmark tasks (its `bench.tasks()`), in pack order."""
    tasks = []
    for name in _loaded:
        try:
            bench = importlib.import_module(f"{__name__}.{name}.bench")
        except ModuleNotFoundError:
            continue
        tasks += bench.tasks()
    return tasks


def bench_fixtures() -> "dict[str, str | bytes]":
    """Every loaded pack's benchmark files (its `bench.FIXTURES`), merged — bench/worlds
    plants them beside the base suite's. Two packs planting the same name is a mistake in one
    of them: it raises rather than let one file silently replace the other — and so does a
    name that is not `bench_*`, which the world would never take away."""
    out: "dict[str, str | bytes]" = {}
    owner: "dict[str, str]" = {}
    for name in _loaded:
        try:
            bench = importlib.import_module(f"{__name__}.{name}.bench")
        except ModuleNotFoundError:
            continue
        for file, body in getattr(bench, "FIXTURES", {}).items():
            if not file.startswith("bench_") or "/" in file:
                raise ValueError(f"pack {name}: fixture {file!r} must be a bench_* file name "
                                 "(the benchmark removes only those)")
            if file in out:
                raise ValueError(f"packs {owner[file]} and {name} both plant {file!r}")
            out[file], owner[file] = body, name
    return out


def bench_workspace_toolkits() -> frozenset:
    """The pack toolkits the benchmark's approver may say yes to (benchmark.bench_approver):
    each loaded pack's `bench.WORKSPACE_TOOLKITS` — tools that write only workspace files, as
    `files` does. A pack may name only its own toolkits; naming another raises."""
    out: set = set()
    for name in _loaded:
        try:
            bench = importlib.import_module(f"{__name__}.{name}.bench")
        except ModuleNotFoundError:
            continue
        kits = set(getattr(bench, "WORKSPACE_TOOLKITS", ()))
        pack = importlib.import_module(f"{__name__}.{name}")
        foreign = kits - set(pack.TOOLKITS)
        if foreign:
            raise ValueError(f"pack {name}: WORKSPACE_TOOLKITS names toolkits it does not own: "
                             f"{', '.join(sorted(foreign))}")
        out |= kits
    return frozenset(out)
