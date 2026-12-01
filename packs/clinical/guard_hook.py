"""
A before-write hook that keeps clinical data files out of folders not approved for them.

core/hooks runs each `before-write` command before Saturn's file tools write, with the target
in SATURN_FILE; a non-zero exit refuses the write and the hook's stderr is the reason. This
script asks packs/clinical/dataguard.check and exits 1 when the folder is not approved for the
data class — so the rule is enforced on every write, not only when the model remembers to ask.

Add to ~/.saturn/hooks.yaml, with the Python that runs Saturn (the repo's .venv/bin/python, or
pipx's ~/.local/pipx/venvs/saturn-agent/bin/python):

    before-write:
      - command: /path/to/python -m packs.clinical.guard_hook --class phi
        timeout: 10

Only data files are checked by default (--all checks every write): .csv .tsv .txt .xlsx .xls
.sas7bdat .dta .sav .parquet .json .rds .feather. Nothing configured for the class blocks
every data-file write, with the reason, until approved_dirs is filled in.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

DATA_SUFFIXES = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".sas7bdat", ".dta", ".sav",
                 ".parquet", ".json", ".rds", ".feather")


def main(argv: "list[str] | None" = None, stdin: "str | None" = None) -> int:
    ap = argparse.ArgumentParser(prog="guard_hook", description=__doc__.split("\n\n")[0])
    ap.add_argument("--class", dest="data_class", default="phi")
    ap.add_argument("--all", action="store_true", help="check every file, not only data files")
    args = ap.parse_args(argv)
    target = os.environ.get("SATURN_FILE", "")
    if not target:
        try:
            target = json.loads(stdin if stdin is not None else sys.stdin.read() or "{}").get("file", "")
        except (ValueError, AttributeError):
            target = ""
    if not target:
        print("guard_hook: no file to check (SATURN_FILE is empty)", file=sys.stderr)
        return 1
    if not args.all and not target.lower().endswith(DATA_SUFFIXES):
        return 0
    from packs.clinical.locations import check

    try:
        result = check(target, args.data_class)
    except Exception as exc:
        print(f"clinical data guard: {exc}", file=sys.stderr)
        return 1
    if result["allowed"]:
        return 0
    where = result.get("approved_folders")
    print(f"clinical data guard: {result['path']} is not approved for {result['data_class']} "
          f"data — {result['rule']}"
          + (f"; approved: {', '.join(where)}" if where else
             f"; {result.get('how_to_configure', '')}"), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
