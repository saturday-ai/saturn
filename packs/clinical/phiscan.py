"""
PHI scan — the HIPAA Safe Harbor identifier categories, checked by pattern and header.

Each of the 18 categories comes back found, not found, checked only by column header, or
cannot be checked by pattern — the last said plainly, because a scan that is silent about
what it cannot see reads as a clean bill of health. Values appear only masked.
"""

from __future__ import annotations

import re

from packs._common import identifiers, tables
from packs._common.profile import _norm_header
from tools.toolspec import register_tool

DETERMINATION = ("This scan looks for patterns. It does not determine whether a data set is "
                 "de-identified; that determination belongs to your IRB and the Data Office.")

# (Safe Harbor category, the identifier categories that count for it, how it is checked)
SAFE_HARBOR = [
    ("names", ("name",), "roster file and name columns only — names in free text that are in "
                         "no roster are not found"),
    ("geographic subdivisions smaller than a state (street address, ZIP)", ("address", "zip"),
     "ZIP by pattern with its context or a ZIP column; street addresses by column header only"),
    ("dates (except year) directly related to an individual, and ages over 89",
     ("date",), "pattern, date columns and an age column"),
    ("telephone numbers", ("phone",), "pattern (U.S. formats)"),
    ("fax numbers", ("phone",), "pattern: a fax number has a phone number's shape, so it is "
                                "counted under telephone numbers"),
    ("email addresses", ("email",), "pattern"),
    ("Social Security numbers", ("ssn",), "pattern (ddd-dd-dddd) and column header"),
    ("medical record numbers", ("mrn",), "column header, and packs.clinical.mrn_pattern when "
                                         "configured"),
    ("health plan beneficiary numbers", ("id_number",), "column header only"),
    ("account numbers", ("account",), "column header, and packs.clinical.account_pattern when "
                                      "configured"),
    ("certificate / license numbers", ("id_number",), "column header only"),
    ("vehicle identifiers and serial numbers", (), None),
    ("device identifiers and serial numbers", (), None),
    ("web URLs", ("url",), "pattern"),
    ("IP addresses", ("ip",), "pattern (IPv4)"),
    ("biometric identifiers (finger and voice prints)", (), None),
    ("full-face photographs and comparable images", (), None),
    ("any other unique identifying number, characteristic or code", (), None),
]
_HEADER_ONLY = {"health plan beneficiary numbers", "certificate / license numbers"}
_AGE = re.compile(r"^(?:age|age_?years|age_?yrs|patient_?age|age_at_\w+)$")


def _extra_patterns() -> dict:
    from config import get_config

    out = {}
    for cat, key in (("mrn", "packs.clinical.mrn_pattern"),
                     ("account", "packs.clinical.account_pattern")):
        rx = str(get_config().get(key, "") or "").strip()
        if rx:
            try:
                re.compile(rx)
            except re.error:
                continue
            out[cat] = rx
    return out


def scan(file_path: str, columns: str = "", roster_file: str = "") -> dict:
    df, path = tables.read_table(file_path)
    cols = tables.pick_columns(df, columns)
    roster = tables.read_roster(roster_file)
    sample = df.head(500).astype(str).values.tolist()
    flagged = identifiers.flag_columns(list(df.columns), sample)
    found = identifiers.scan_table(list(df.columns), df.astype(str).values.tolist(), scan=cols,
                                   roster=roster, extra_patterns=_extra_patterns(),
                                   flagged={c: k for c, k in flagged.items() if c in cols})
    for f in found.values():
        f.pop("rows", None)
    ages = {}
    for c in cols:
        if _AGE.match(_norm_header(c)):
            vals = tables.numeric(df[c])
            over = int((vals > 89).sum())
            ages[c] = over
    return {"file": tables.shown_path(path), "path": path, "rows": int(len(df)),
            "columns_scanned": cols, "found": found, "identifier_columns": flagged,
            "ages_over_89": ages, "roster_names": len(roster)}


@register_tool("read_only")
def phi_scan(file_path: str, columns: str = "", roster_file: str = "") -> dict:
    """Scans a data file (CSV, TSV, .xlsx) for the HIPAA Safe Harbor identifier categories:
    for each, found / not found / checked by column header only / cannot be checked by pattern
    (biometrics, photos, device and vehicle ids, "any other unique number" — said plainly).
    Gives counts, rows affected, columns, and the first 5 locations with MASKED values; dates
    finer than a year, ZIPs, and ages over 89 when an age column exists. columns: a
    comma-separated subset (default all). roster_file: a list of participant / patient names
    to look for (names are otherwise found only in name columns). Never call a file
    de-identified: the result says who decides that."""
    s = scan(file_path, columns, roster_file)
    found = s["found"]
    categories = []
    for label, cats, how in SAFE_HARBOR:
        if how is None:
            categories.append({"category": label, "status": "cannot be checked by pattern"})
            continue
        hits = {c: found[c] for c in cats if c in found}
        if label.startswith("dates"):
            over = {c: n for c, n in s["ages_over_89"].items() if n}
            entry = {"category": label,
                     "status": "found" if hits or over else "not found",
                     "how": how}
            if hits:
                entry["dates_finer_than_year"] = found["date"]
            if s["ages_over_89"]:
                entry["ages_over_89"] = s["ages_over_89"]
            categories.append(entry)
            continue
        if label.startswith("fax"):
            categories.append({"category": label, "status": "see telephone numbers",
                               "how": how})
            continue
        if label in _HEADER_ONLY:
            hit = {c: found[c] for c in cats if c in found}
            categories.append({"category": label,
                               "status": "found" if hit else "checked by column header only",
                               "how": how, **({"detail": hit} if hit else {})})
            continue
        entry = {"category": label, "status": "found" if hits else "not found", "how": how}
        for c, v in hits.items():
            entry[c] = v
        categories.append(entry)
    return {"file": s["file"], "rows": s["rows"], "columns_scanned": len(s["columns_scanned"]),
            "safe_harbor": categories,
            "identifier_columns": s["identifier_columns"],
            "note": identifiers.REVIEW_NOTE + " " + DETERMINATION}
