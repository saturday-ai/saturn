"""
Datasets — what is in this file, computed (packs/_common/profile.py), identifiers withheld.
"""

from __future__ import annotations

from packs._common import tables
from packs._common.profile import profile_frame
from tools.toolspec import register_tool


@register_tool("read_only", untrusted=True)
def profile_dataset(file_path: str, sheet: str = "") -> dict:
    """What a CSV, TSV or Excel (.xlsx) data file holds: the row count and, per column, its
    type (numeric, integer, categorical, date, text, id-like), n and % missing, unique values;
    min/max/mean/sd/median/IQR for numbers; levels with counts for a categorical column of 20
    levels or fewer. `problems` lists numbers stored as text, mixed types, empty columns,
    duplicate rows and ids, and missing-data codes (-9, -8, 99, 999, '.') — flagged, never
    recoded. Columns that look like identifiers (names, emails, phones, dates of birth, …) are
    listed by category with their values withheld. `sheet` picks an Excel sheet; empty is the
    first. Call this before any analysis: never guess a column's name or type."""
    df, path = tables.read_table(file_path, sheet)
    out = {"file": tables.shown_path(path)}
    out.update(profile_frame(df))
    return out
