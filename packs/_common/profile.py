"""
Profile: what a data file holds, column by column, computed and with identifiers withheld.

The shared core of the stats pack's `profile_dataset` and the clinical pack's `profile_extract`
(which adds the clinical column shapes on top). It lives here, not in either pack, so neither
pack needs the other installed.

What it never does: show a value from a column `identifiers.flag_columns` flagged (its summary
is "withheld: looks like <category>"), show a date finer than its year, dump rows, or change a
value (a sentinel code is flagged, never recoded). Any other text it shows — a categorical
level, an example of a problem — passes through `safe`, which masks whatever identifier a
pattern finds in it.
"""

from __future__ import annotations

import re
import warnings

import pandas as pd

from packs._common import identifiers
from packs._common.tables import MISSING, is_missing, numeric

MAX_LEVELS = 20
MAX_COLUMNS = 60          # columns described in full; the rest are named only
_SAMPLE_ROWS = 500        # rows flag_columns reads
_ID_HEADER = re.compile(r"(?:^|_)(?:id|uid|uuid|guid|key|record|recordid|case|caseid|"
                        r"respondent|subject|participant|pid|sid)(?:_|$)")
_TEXT_NUMBER = re.compile(r"^\s*[<>≤≥]?=?\s*-?[\d,]*\.?\d+\s*$")
_SENTINELS = (-9.0, -8.0, 99.0, 999.0)


def _norm_header(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def id_header(name: str) -> bool:
    return bool(_ID_HEADER.search(_norm_header(name)))


# Two to four capitalised words in a row ("Robert Smith", "Mary Ann Lee") may be a name, which
# no pattern can tell: shown text masks them. "New York" is masked too — the safe direction.
_CAPITALISED = re.compile(r"\b[A-Z][a-z'’-]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z'’-]+){1,3}\b")


def safe(text) -> str:
    """`text` with every identifier a pattern finds in it masked, and every run of two to four
    capitalised words (a possible name) masked as one."""
    text = str(text)
    out, at = [], 0
    for h in identifiers.scan_text(text):
        out += [text[at:h.start], h.masked]
        at = h.end
    text = "".join(out + [text[at:]])
    return _CAPITALISED.sub(lambda m: identifiers.mask(m.group(0), "name"), text)


def _free_text(levels) -> bool:
    """Levels that read like sentences (long, or many words) are notes, not categories."""
    return any(len(str(v)) > 40 or len(str(v).split()) > 4 for v in levels)


def num(x, digits: int = 4):
    """A float rounded to `digits` significant figures for a result (ints stay ints)."""
    if x is None or (isinstance(x, float) and (x != x)):
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    if f.is_integer() and abs(f) < 1e15:
        return int(f)
    return float(f"{f:.{digits}g}")


def _dates(values: pd.Series) -> "pd.Series | None":
    """The column as datetimes when nearly every value reads as a date with a day in it."""
    text = values.astype(str).str.strip()
    if not text.str.contains(r"[-/]|[A-Za-z]{3}", regex=True).mean() >= 0.9:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    return parsed if parsed.notna().mean() >= 0.9 else None


def infer_type(name: str, values: pd.Series) -> "tuple[str, pd.Series | None]":
    """(type, parsed) for the non-missing `values` of a column: numeric, integer, date,
    categorical, text or id-like. `parsed` is the numbers or datetimes, when there are any."""
    if values.empty:
        return "empty", None
    nums = numeric(values)
    n, unique = len(values), values.nunique()
    if nums.notna().all():
        if id_header(name) and unique == n and n >= 10:
            return "id-like", nums
        if (nums == nums.round()).all():
            return ("categorical" if unique <= 2 and n > 2 else "integer"), nums
        return "numeric", nums
    dates = _dates(values)
    if dates is not None:
        return "date", dates
    if unique == n and n >= 10 and (id_header(name) or
                                    not values.astype(str).str.contains(r"\s").any()):
        return "id-like", None
    if unique <= MAX_LEVELS or unique <= 0.05 * n:
        return "categorical", None
    return "text", None


def _numeric_problems(col: str, raw: pd.Series) -> "list[str]":
    """Numbers written as text, mixed types and sentinel codes, in a mostly-numeric column."""
    text = raw.astype(str)
    strict = numeric(raw)
    looks = text.map(lambda v: bool(_TEXT_NUMBER.match(v)))
    if len(raw) == 0 or (looks | strict.notna()).mean() < 0.5:
        return []     # not a numeric column: nothing here is a number written as text
    out = []
    as_text = text[strict.isna() & looks]
    padded = text[strict.notna() & (text != text.str.strip())]
    written = pd.concat([as_text, padded])
    if len(written):
        ex = ", ".join(repr(safe(v)) for v in list(dict.fromkeys(written))[:3])
        out.append(f"{col}: {len(written)} number(s) stored as text (e.g. {ex}) — a thousands "
                   "comma, a < or > sign, or a space")
    dots = int((text.str.strip() == ".").sum())
    other = text[strict.isna() & ~text.map(lambda v: bool(_TEXT_NUMBER.match(v)))
                 & (text.str.strip() != ".")]
    if len(other):
        ex = ", ".join(repr(safe(v)) for v in list(dict.fromkeys(other))[:3])
        out.append(f"{col}: mixed types — {len(other)} value(s) that are not numbers among "
                   f"numbers (e.g. {ex})")
    vals = strict.dropna()
    for code in _SENTINELS:
        hits = int((vals == code).sum())
        if not hits:
            continue
        if code > 0:   # 99 / 999 only when they stand apart from the rest, like a code
            rest = vals[vals != code]
            if rest.empty or code != vals.max() or rest.max() >= 0.9 * code:
                continue
        out.append(f"{col}: {hits} value(s) of {num(code)} — a common missing-data code in "
                   "survey data; check the codebook (not recoded)")
    if dots:
        out.append(f"{col}: {dots} value(s) of '.' — a common missing-data code (SAS/Stata); "
                   "check the codebook (not recoded)")
    return out


def profile_frame(df: pd.DataFrame, *, extra_flags: "dict[str, str] | None" = None) -> dict:
    """{rows, columns: [...], identifier_columns, problems, note} for `df` (text cells)."""
    columns = list(df.columns)
    sample = df.head(_SAMPLE_ROWS).astype(str).values.tolist()
    flagged = identifiers.flag_columns(columns, sample)
    flagged.update(extra_flags or {})
    problems: "list[str]" = []
    described = []
    for i, col in enumerate(columns):
        raw = df[col]
        missing = is_missing(raw)
        present = raw[~missing]
        entry = {"name": col, "n": int(len(present)),
                 "missing_pct": num(100.0 * missing.mean() if len(raw) else 0.0, 3),
                 "unique": int(present.nunique())}
        if col in flagged:
            entry["type"] = "identifier"
            entry["summary"] = f"withheld: looks like {flagged[col]}"
            if i < MAX_COLUMNS:
                described.append(entry)
            if present.empty:
                problems.append(f"{col}: empty — no values at all")
            continue
        kind, parsed = infer_type(col, present)
        entry["type"] = kind
        if kind == "empty":
            problems.append(f"{col}: empty — no values at all")
        elif kind in ("numeric", "integer") and parsed is not None:
            q1, q3 = parsed.quantile(0.25), parsed.quantile(0.75)
            entry.update(min=num(parsed.min()), max=num(parsed.max()), mean=num(parsed.mean()),
                         sd=num(parsed.std()) if len(parsed) > 1 else None,
                         median=num(parsed.median()), iqr=num(q3 - q1))
        elif kind == "date" and parsed is not None:
            entry["range"] = f"{parsed.min().year} – {parsed.max().year}"
            entry["note"] = "days withheld: a date finer than its year can identify a person"
        if kind in ("categorical",) or (kind == "integer" and entry["unique"] <= MAX_LEVELS
                                        and entry["unique"] <= 10):
            counts = present.astype(str).str.strip().value_counts()
            if len(counts) <= MAX_LEVELS and _free_text(counts.index):
                entry["type"] = "text"
                entry["summary"] = "free text: levels not listed"
            elif len(counts) <= MAX_LEVELS:
                entry["levels"] = {safe(k): int(v) for k, v in counts.items()}
        if kind == "id-like":
            dup = int(present.duplicated().sum())
            if dup:
                problems.append(f"{col}: {dup} duplicate value(s) in an id column")
        elif id_header(col) and kind not in ("empty",):
            dup = int(present.duplicated().sum())
            if dup and entry["unique"] > 0.5 * len(present):
                problems.append(f"{col}: {dup} duplicate value(s) in an id column")
        if kind not in ("date", "empty"):
            problems += _numeric_problems(col, present)
        if i < MAX_COLUMNS:
            described.append(entry)
    dup_rows = int(df.duplicated().sum())
    if dup_rows:
        problems.append(f"{dup_rows} duplicate row(s) — every column the same as an earlier row")
    out = {"rows": int(len(df)), "n_columns": len(columns), "columns": described,
           "identifier_columns": {c: flagged[c] for c in columns if c in flagged},
           "problems": problems}
    if len(columns) > MAX_COLUMNS:
        out["more_columns"] = columns[MAX_COLUMNS:]
    if flagged:
        out["identifier_note"] = ("Columns that look like identifiers are listed by category "
                                  "only; their values are withheld. " + identifiers.REVIEW_NOTE)
    return out


__all__ = ["MISSING", "profile_frame", "infer_type", "safe", "num", "id_header", "MAX_LEVELS"]
