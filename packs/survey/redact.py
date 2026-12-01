"""
Redaction — find identifiers in survey text (scan_identifiers) and write a copy with each one
replaced by its category tag (redact_file). Values are only ever reported masked, and every
result says that pattern matching does not guarantee de-identification.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from packs._common import identifiers, tables
from tools.toolspec import ToolError, register_tool


def _text_columns(df: pd.DataFrame, columns: str) -> "list[str]":
    """The named columns, or every column that is not purely numbers."""
    if str(columns or "").strip():
        return tables.pick_columns(df, columns)
    out = []
    for c in df.columns:
        present = df.loc[~tables.is_missing(df[c]), c]
        if len(present) and tables.numeric(present).isna().any():
            out.append(c)
    return out


def _setup(file_path, columns, roster_file):
    df, path = tables.read_table(file_path)
    flagged = identifiers.flag_columns(list(df.columns), df.head(500).astype(str).values.tolist())
    cols = _text_columns(df, columns)
    if not str(columns or "").strip():     # a phone column of bare digits is still scanned
        cols += [c for c in df.columns if c in flagged and c not in cols]
    roster = tables.read_roster(roster_file)
    return df, path, cols, roster, {c: k for c, k in flagged.items() if c in cols}


@register_tool("read_only")
def scan_identifiers(file_path: str, columns: str = "", roster_file: str = "") -> dict:
    """Finds identifiers in a survey file's text columns (default every text column; or a
    comma-separated list): emails, phone numbers, SSNs, dates finer than a year, ZIPs, URLs, IP
    addresses, names from roster_file (a participant / interviewer list) and columns that are
    names, addresses or the like by their header. Per category: the count, the rows affected,
    and the first 5 locations as (row, column) with the value MASKED — never the value itself."""
    df, path, cols, roster, flagged = _setup(file_path, columns, roster_file)
    found = identifiers.scan_table(list(df.columns), df.astype(str).values.tolist(), scan=cols,
                                   roster=roster, flagged=flagged)
    for f in found.values():
        f.pop("rows", None)
    return {"file": tables.shown_path(path), "rows": int(len(df)), "columns_scanned": cols,
            "found": found, "total": sum(f["count"] for f in found.values()),
            "identifier_columns": flagged, "note": identifiers.REVIEW_NOTE}


@register_tool("side_effecting")
def redact_file(file_path: str, out_file: str, columns: str = "", categories: str = "all",
                roster_file: str = "") -> dict:
    """Writes a redacted copy of a survey file to out_file: each identifier found (as
    scan_identifiers finds them) replaced by its category in brackets — [NAME], [PHONE],
    [EMAIL] … — and a cell of a name / address / other identifier column replaced whole.
    categories: "all" or a comma-separated list (e.g. "phone,email"). Also writes
    <out_file stem>.redaction-report.md beside it: counts per category and column, the rows
    changed, the settings, a timestamp. Never overwrites the source. Review the copy before
    using it: pattern matching does not guarantee de-identification."""
    df, path, cols, roster, flagged = _setup(file_path, columns, roster_file)
    wanted = None
    if str(categories or "all").strip().lower() != "all":
        wanted = {c.strip().lower() for c in str(categories).split(",") if c.strip()}
        bad = wanted - set(identifiers.CATEGORIES)
        if bad:
            raise ToolError(f"unknown categories {sorted(bad)}; use all or some of "
                            f"{', '.join(identifiers.CATEGORIES)}")
    target = tables.prepare_write(out_file, "redact_file", inputs=(path,))
    report = target.with_name(target.stem + ".redaction-report.md")
    report = tables.prepare_write(str(report), "redact_file", inputs=(path,))
    out = df.copy()
    per_cat, per_col, changed = {}, {}, set()
    for c in cols:
        for r, cell in enumerate(df[c].astype(str)):
            if not cell.strip() or cell.strip().lower() in tables.MISSING:
                continue
            hits = identifiers.scan_text(cell, roster=roster)
            if c in flagged and (wanted is None or flagged[c] in wanted):
                new, counted = f"[{flagged[c].upper()}]", [flagged[c]]
            else:
                hits = [h for h in hits if wanted is None or h.category in wanted]
                if not hits:
                    continue
                new, counted = identifiers.redact(cell, hits), [h.category for h in hits]
            out.iat[r, df.columns.get_loc(c)] = new
            changed.add(r + 1)
            per_col[c] = per_col.get(c, 0) + len(counted)
            for k in counted:
                per_cat[k] = per_cat.get(k, 0) + 1
    if target.suffix.lower() in (".xlsx", ".xlsm"):
        out.to_excel(target, index=False)
    else:
        out.to_csv(target, index=False, sep="\t" if target.suffix.lower() == ".tsv" else ",")
    rows = sorted(changed)
    lines = [f"# Redaction report: {tables.shown_path(target)}", "",
             f"- Source: `{tables.shown_path(path)}` (not changed)",
             f"- Written: {datetime.now().isoformat(timespec='seconds')}",
             f"- Columns scanned: {', '.join(cols) or '(none)'}",
             f"- Categories: {categories or 'all'}",
             f"- Roster: {'given' if roster else 'none'}", "",
             "## Replaced, by category", ""]
    lines += [f"- {k}: {n}" for k, n in sorted(per_cat.items())] or ["- none"]
    lines += ["", "## Replaced, by column", ""]
    lines += [f"- {k}: {n}" for k, n in sorted(per_col.items())] or ["- none"]
    lines += ["", f"## Rows changed ({len(rows)})", "",
              ", ".join(map(str, rows)) if rows else "none", "",
              "## Review before use", "", identifiers.REVIEW_NOTE, ""]
    report.write_text("\n".join(lines), encoding="utf-8")
    tables.finish_write(target, "redact_file")
    tables.finish_write(report, "redact_file")
    return {"file": tables.shown_path(target), "report": tables.shown_path(report),
            "replaced": per_cat, "rows_changed": len(rows),
            "note": "Review the copy before using it. " + identifiers.REVIEW_NOTE}
