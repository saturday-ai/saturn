"""
Extract — what is in a clinical data extract, computed, identifiers withheld.

profile_extract is the shared profile (packs/_common/profile.py — shared through _common so
this pack does not need the stats pack installed) plus clinical column shapes: code systems
(ICD-10-CM, LOINC, CPT — shapes and counts only, no lookups), date hints, lab units and keys.
data_dictionary writes the same, one row per column, with an empty description to fill in.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from packs._common import tables
from packs._common.profile import _dates, id_header, num, profile_frame, safe
from tools.toolspec import register_tool

ICD10 = re.compile(r"^[A-TV-Z][0-9][0-9AB](\.?[0-9A-TV-Z]{1,4})?$")
LOINC = re.compile(r"^\d{1,5}-\d$")
CPT = re.compile(r"^(?:\d{5}|\d{4}[A-Z])$")
_HEADER_HINT = {
    "ICD-10-CM": re.compile(r"(?:^|_)(?:icd|icd10|icd_?10|dx|diag|diagnosis)(?:_|$)"),
    "LOINC": re.compile(r"(?:^|_)loinc(?:_|$)"),
    "CPT": re.compile(r"(?:^|_)(?:cpt|hcpcs|proc|procedure)(?:_|$)"),
}
_SHAPE = {"ICD-10-CM": ICD10, "LOINC": LOINC, "CPT": CPT}
_TEST = re.compile(r"^(?:lab_?name|lab_?test|test_?name|test|component(?:_name)?|lab|"
                   r"analyte|result_?name)$")
_VALUE = re.compile(r"^(?:lab_?value|lab_?result|result_?value|result|value|ord_?value)$")
_UNIT = re.compile(r"^(?:lab_?units?|units?|result_?units?|reference_?unit)$")
_PATIENT = re.compile(r"^(?:patient_?id|pat_?id|person_?id|subject_?id|study_?id|pid|"
                      r"patient|patient_?key|mrn)$")
_ENCOUNTER = re.compile(r"^(?:encounter_?id|enc_?id|visit_?id|csn|encounter|admission_?id|"
                        r"hadm_?id)$")

HINT = ("a hint, not a finding: extracts with shifted dates (a common de-identification "
        "step) can look like this, and so can a real pattern in the data")


def _h(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _find(df, given: str, rx) -> "str | None":
    if str(given or "").strip():
        return tables.column(df, given)
    return next((c for c in df.columns if rx.match(_h(c))), None)


def code_system(name: str, values: pd.Series) -> "tuple[str, int, int, list] | None":
    """(system, valid, malformed, malformed examples) for a code column: named by its header
    (dx, icd, loinc, cpt, …) or, for ICD-10 and LOINC, by most of its values having the shape.
    CPT's five digits are too common a shape to trust without the header."""
    vals = values.astype(str).str.strip()
    vals = vals[vals != ""]
    if vals.empty:
        return None
    h = _h(name)
    for system, rx in _SHAPE.items():
        ok = vals.map(lambda v, rx=rx: bool(rx.match(v)))
        named = bool(_HEADER_HINT[system].search(h))
        if named or (system != "CPT" and ok.mean() >= 0.5):
            bad = vals[~ok]
            return (system, int(ok.sum()), int(len(bad)),
                    [safe(v) for v in list(dict.fromkeys(bad))[:3]])
    return None


def _date_hints(name: str, parsed: pd.Series) -> dict:
    d = parsed.dropna()
    out = {"column": name, "range": f"{d.min().year} – {d.max().year}"}
    future = int((d > pd.Timestamp(datetime.now())).sum())
    weekend = float((d.dt.day_of_week >= 5).mean()) if len(d) else 0.0
    hints = []
    if future:
        hints.append(f"{future} date(s) are in the future")
    if len(d) >= 20 and weekend > 0.4:
        hints.append(f"{weekend:.0%} fall on a weekend, where clinic data is mostly weekdays")
    if len(d) >= 20 and d.dt.day_of_week.nunique() == 1:
        hints.append("every date falls on the same weekday")
    if hints:
        out["shift_hint"] = "; ".join(hints) + f" — {HINT}"
    return out


def _labs(df, test_col, value_col, unit_col) -> "dict | None":
    if not (test_col and value_col):
        return None
    d = df[[c for c in (test_col, value_col, unit_col) if c]].copy()
    d = d[~tables.is_missing(d[test_col])]
    out = {"test_column": test_col, "value_column": value_col, "unit_column": unit_col,
           "tests": {}, "mixed_units": []}
    for test, part in d.groupby(d[test_col].astype(str).str.strip()):
        entry = {"rows": int(len(part))}
        if unit_col:
            units = part[unit_col].astype(str).str.strip().replace("", "(none)").value_counts()
            entry["units"] = {safe(u): int(n) for u, n in units.items()}
            if len(units) > 1:
                out["mixed_units"].append(f"{safe(test)}: {', '.join(map(safe, units.index))}")
        vals = part[value_col]
        present = vals[~tables.is_missing(vals)]
        text = present[tables.numeric(present).isna()].astype(str).str.strip()
        if len(text):
            entry["non_numeric"] = {safe(v): int(n) for v, n in text.value_counts().head(5).items()}
        out["tests"][safe(test)] = entry
    if len(out["tests"]) > 40:
        out["tests"] = dict(list(out["tests"].items())[:40])
        out["tests_note"] = "first 40 tests shown"
    return out


def _keys(df, patient_col, encounter_col) -> dict:
    out = {}
    if patient_col:
        counts = df.loc[~tables.is_missing(df[patient_col]), patient_col].value_counts()
        if len(counts):
            out["rows_per_patient"] = {"column": patient_col, "patients": int(len(counts)),
                                       "min": int(counts.min()), "median": num(counts.median()),
                                       "max": int(counts.max())}
    if encounter_col:
        enc = df.loc[~tables.is_missing(df[encounter_col]), encounter_col]
        out["duplicate_encounter_ids"] = {"column": encounter_col,
                                          "duplicates": int(enc.duplicated().sum())}
    return out


def profile(file_path: str, sheet: str = "", test_column: str = "", value_column: str = "",
            unit_column: str = "", patient_column: str = "", encounter_column: str = "") -> dict:
    df, path = tables.read_table(file_path, sheet)
    base = profile_frame(df)
    flagged = base["identifier_columns"]
    codes, dates = [], []
    for c in base["columns"]:
        name = c["name"]
        if name in flagged:
            continue
        found = code_system(name, df[name])
        if found:
            system, ok, bad, ex = found
            codes.append({"column": name, "system": system, "well_formed": ok, "malformed": bad,
                          **({"malformed_examples": ex} if ex else {})})
            c["code_system"] = system
        if c.get("type") == "date":
            parsed = _dates(df.loc[~tables.is_missing(df[name]), name])
            if parsed is not None:
                dates.append(_date_hints(name, parsed))
    test_col = _find(df, test_column, _TEST)
    value_col = _find(df, value_column, _VALUE)
    unit_col = _find(df, unit_column, _UNIT)
    patient_col = _find(df, patient_column, _PATIENT)
    encounter_col = _find(df, encounter_column, _ENCOUNTER)
    out = {"file": tables.shown_path(path), **base, "codes": codes, "dates": dates,
           "code_note": "shapes and counts only: no code is looked up or described"}
    labs = _labs(df, test_col, value_col, unit_col)
    if labs:
        out["labs"] = labs
    out.update(_keys(df, patient_col, encounter_col))
    out["_frame"] = df
    out["_path"] = path
    return out


@register_tool("read_only", untrusted=True)
def profile_extract(file_path: str, sheet: str = "", test_column: str = "",
                    value_column: str = "", unit_column: str = "", patient_column: str = "",
                    encounter_column: str = "") -> dict:
    """What a clinical data extract (CSV, TSV, .xlsx) holds: per column its type, missingness
    and summary (identifier-like columns withheld by category, dates shown by year only), plus
    clinical shapes: code columns (ICD-10-CM, LOINC, CPT — shapes and malformed counts, no
    lookups), date ranges with a shifted-date hint, lab tests with their units (flagging a test
    reported in more than one unit) and non-numeric results, rows per patient and duplicate
    encounter ids. Test/value/unit and patient/encounter columns are found by header, or name
    them. Never guess what a column means: use this."""
    out = profile(file_path, sheet, test_column, value_column, unit_column, patient_column,
                  encounter_column)
    out.pop("_frame"), out.pop("_path")
    return out


def _dictionary_rows(p: dict) -> "list[dict]":
    codes = {c["column"]: c["system"] for c in p["codes"]}
    dates = {d["column"]: d["range"] for d in p["dates"]}
    rows = []
    for c in p["columns"]:
        name = c["name"]
        if c.get("type") == "identifier":
            summary = c["summary"].replace("withheld: ", "withheld (") + ")"
        elif name in dates:
            summary = f"years {dates[name]}"
        elif "levels" in c:
            summary = "; ".join(f"{k} ({v})" for k, v in c["levels"].items())
        elif "min" in c:
            summary = f"{c['min']} – {c['max']}"
        else:
            summary = f"{c.get('unique', 0)} distinct values"
        rows.append({"name": name, "type": c.get("type", ""), "missing_pct": c["missing_pct"],
                     "range_or_levels": summary, "code_system": codes.get(name, ""),
                     "description": ""})
    return rows


@register_tool("side_effecting")
def data_dictionary(file_path: str, out_file: str, sheet: str = "") -> dict:
    """Writes a data dictionary for a clinical extract to out_file — Markdown, or CSV when
    out_file ends in .csv: one row per column with its name, type, % missing, range (numbers;
    dates by year) or levels (20 or fewer, with counts), code system, and an empty description
    for the researcher to fill in. Identifier-like columns are listed as withheld, with no
    levels or ranges. Never overwrites the extract."""
    p = profile(file_path, sheet)
    target = tables.prepare_write(out_file, "data_dictionary", inputs=(p["_path"],))
    rows = _dictionary_rows(p)
    if target.suffix.lower() == ".csv":
        pd.DataFrame(rows).to_csv(target, index=False)
    else:
        esc = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
        head = ["name", "type", "missing_pct", "range_or_levels", "code_system", "description"]
        lines = [f"# Data dictionary: {p['file']}", "",
                 f"{p['rows']} rows, {p['n_columns']} columns. Generated "
                 f"{datetime.now():%Y-%m-%d}; fill in the descriptions.", "",
                 "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(esc(r[k]) for k in head) + " |" for r in rows]
        if p["identifier_columns"]:
            lines += ["", "Identifier-like columns are withheld: their values are not listed. "
                          "Pattern matching does not guarantee de-identification."]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tables.finish_write(target, "data_dictionary")
    return {"file": tables.shown_path(target), "columns": len(rows),
            "withheld": list(p["identifier_columns"]),
            "note": "The description column is empty for the researcher to fill in."}
