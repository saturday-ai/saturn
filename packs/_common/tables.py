"""
Tables: read a data file the user named, and the one write path for a pack tool that writes.

Reading goes through tools/files._resolve (core/workspace — the ONE containment check), so a
pack tool reaches exactly the folders the file tools do. Every cell is read as text (`dtype=str`)
so a profile can see "12 " and "1,200" as they were written; a tool that needs numbers asks
`numeric`.

Writing follows tools/files.write_file: resolve, refuse the input file itself, the control-file
check and the user's before-write hooks (`_check_write_allowed`), then a snapshot so /undo
restores, then the after-write hooks. `prepare_write` does everything before the bytes land;
`finish_write` the after-write hooks.

pandas is imported here, so only a pack whose extra pulls pandas in imports this module.
"""

from __future__ import annotations

import difflib
from pathlib import Path

import pandas as pd

from tools.toolspec import ToolError

MISSING = frozenset({"", "na", "n/a", "nan", "null", "none", "#n/a"})
DEFAULT_MAX_MB = 200
_TEXT = (".csv", ".tsv", ".tab", ".txt")
_EXCEL = (".xlsx", ".xlsm")


def resolve_input(file_path: str) -> Path:
    """The file `file_path` names inside a reachable folder; ToolError otherwise."""
    from tools import files

    _, target, error = files._resolve(str(file_path))
    if error:
        raise ToolError(error)
    if not target.is_file():
        raise ToolError(f"File not found in the workspace: {file_path}. List the folder with "
                        "list_directory or find_files to get the exact name.")
    return target


def max_mb() -> float:
    from config import get_config

    try:
        return float(get_config().get("packs.max_file_mb", DEFAULT_MAX_MB))
    except (TypeError, ValueError):
        return float(DEFAULT_MAX_MB)


def read_table(file_path: str, sheet: str = "") -> "tuple[pd.DataFrame, Path]":
    """A CSV, TSV or XLSX as a DataFrame of text cells (missing = ""), and its path. `sheet`
    picks an Excel sheet by name or 1-based number; empty is the first."""
    path = resolve_input(file_path)
    size_mb = path.stat().st_size / 1e6
    limit = max_mb()
    if size_mb > limit:
        raise ToolError(f"{path.name} is {size_mb:.0f} MB, over the {limit:g} MB a pack tool "
                        "reads. Work on a sample: e.g. the first 100000 rows "
                        f"(`head -n 100001 {path.name} > sample.csv`), or a random sample "
                        "saved from R or pandas; packs.max_file_mb in config.yaml sets the "
                        "limit.")
    suffix = path.suffix.lower()
    try:
        if suffix in _EXCEL:
            which: "str | int" = 0
            if str(sheet).strip():
                s = str(sheet).strip()
                which = int(s) - 1 if s.isdigit() else s
            df = pd.read_excel(path, sheet_name=which, dtype=str, keep_default_na=False,
                               engine="openpyxl")
        elif suffix in _TEXT:
            sep = "\t" if suffix in (".tsv", ".tab") else None
            df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False,
                             engine="python", encoding="utf-8-sig", skipinitialspace=False)
        else:
            raise ToolError(f"{path.name}: a pack tool reads .csv, .tsv and .xlsx files, not "
                            f"{suffix or 'a file with no extension'}")
    except ToolError:
        raise
    except ValueError as exc:
        if "Worksheet" in str(exc) or "sheet" in str(exc).lower():
            sheets = pd.ExcelFile(path, engine="openpyxl").sheet_names
            raise ToolError(f"{path.name} has no sheet {sheet!r}; its sheets are "
                            f"{', '.join(sheets)}") from None
        raise ToolError(f"cannot read {path.name} as a table: {exc}") from None
    except Exception as exc:
        raise ToolError(f"cannot read {path.name} as a table: {exc}") from None
    df.columns = [str(c) for c in df.columns]
    return df.fillna(""), path


def column(df: pd.DataFrame, name: str, what: str = "column") -> str:
    """The real column `name` refers to (exact, else the one case-insensitive match); ToolError
    naming the closest columns when there is none."""
    name = str(name).strip()
    if name in df.columns:
        return name
    folded = [c for c in df.columns if c.lower() == name.lower()]
    if len(folded) == 1:
        return folded[0]
    close = difflib.get_close_matches(name, list(df.columns), n=3, cutoff=0.5)
    close += [c for c in df.columns if c.lower() == name.lower() and c not in close]
    hint = f" — closest: {', '.join(close)}" if close else ""
    raise ToolError(f"{what} {name!r} is not in the file{hint}. Its columns are: "
                    f"{', '.join(list(df.columns)[:40])}{' …' if len(df.columns) > 40 else ''}")


def is_missing(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(MISSING)


def numeric(series: pd.Series) -> pd.Series:
    """The column as numbers: missing and anything that is not a plain number are NaN."""
    s = series.astype(str).str.strip()
    s = s.where(~s.str.lower().isin(MISSING))
    return pd.to_numeric(s, errors="coerce")


def same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b))
    except OSError:
        return False


def prepare_write(out_file: str, tool: str, *, inputs: "tuple[Path, ...]" = ()) -> Path:
    """The checked path `out_file` names, ready to write: inside a reachable folder, not one of
    `inputs` (a pack tool never overwrites the file it read), not a control file, allowed by
    the before-write hooks, its folder made, its current state snapshotted for /undo."""
    from stores.snapshots import snapshot_file
    from tools import files

    if not str(out_file or "").strip():
        raise ToolError("out_file is empty: name the file to write, e.g. 'results.csv'")
    _, target, error = files._resolve(str(out_file))
    if error:
        raise ToolError(error)
    for src in inputs:
        if src is not None and same_file(Path(src), target):
            raise ToolError(f"out_file is the input file {Path(src).name}: a pack tool never "
                            "overwrites the file it read — name a new file")
    if target.is_dir():
        raise ToolError(f"out_file {out_file} is a folder; name a file inside it")
    try:
        files._check_write_allowed(target, tool)
    except PermissionError as exc:
        raise ToolError(str(exc)) from None
    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot_file(target)
    return target


def finish_write(target: Path, tool: str) -> None:
    from core import hooks

    hooks.run("after-write", file=str(target), tool=tool)


def shown_path(target: Path) -> str:
    from core import workspace

    try:
        return workspace.relative(target)
    except Exception:
        return str(target)


def read_roster(file_path: str) -> "set[str]":
    """Names from a roster file (participants, interviewers): one per line in a .txt, or a
    table's `name` / `full_name` column (else its first column). The names are used to find,
    never returned."""
    if not str(file_path or "").strip():
        return set()
    path = resolve_input(file_path)
    if path.suffix.lower() in (".txt", ".md", ""):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return {" ".join(x.split()) for x in lines if x.strip()}
    df, _ = read_table(file_path)
    cols = {c.lower().strip(): c for c in df.columns}
    col = cols.get("name") or cols.get("full_name") or cols.get("full name") or df.columns[0]
    if "first_name" in cols and "last_name" in cols:
        names = df[cols["first_name"]].str.strip() + " " + df[cols["last_name"]].str.strip()
    else:
        names = df[col]
    return {" ".join(str(x).split()) for x in names if str(x).strip()}


def pick_columns(df: pd.DataFrame, columns: str) -> "list[str]":
    """The columns a comma-separated `columns` names (each checked), or every column."""
    names = [c.strip() for c in str(columns or "").split(",") if c.strip()]
    return [column(df, n) for n in names] if names else list(df.columns)
