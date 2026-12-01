"""
Identifiers: find text that looks like it identifies a person, and mask it.

Every pack tool that reads research data goes through here, because whatever a tool returns
enters the model's context, and stores/trace.py records every model call's input in the trace
database. A tool that printed a participant's phone number would write it there. So a tool
reports identifiers by category, location and count, with each value masked (`mask`), and a
profile omits example values for a flagged column (`flag_columns`).

What is found, and how:

  email, phone (U.S., any usual format), ssn (ddd-dd-dddd), date (finer than a year: ISO,
  m/d/yyyy, "Month d, yyyy", "d Month yyyy", "Month yyyy"), url, ip (IPv4)
      by pattern, in `scan_text`.
  zip (5 and 9 digit)
      by pattern WITH context in free text — after a state code ("MI 48109") or the word zip
      or postal — since a bare five-digit number is as often an income; a ZIP column by header.
  mrn, account, id_number
      have no universal shape: only from `extra_patterns`, which a pack's config supplies.
  name
      cannot be found reliably by a pattern. Names come from (a) a `roster` the user gives (a
      participant or interviewer list) and (b) columns flagged by their header. There is no
      named-entity model in this version, so a name that is in no roster and no name column is
      NOT found.
  address
      only by header (an `address` / `street` column) — a street address has no shape a
      pattern can trust.

Pattern matching does not guarantee de-identification (REVIEW_NOTE): every tool that reports
what this module found says so. Stdlib only (`re`).
"""

from __future__ import annotations

import re
from typing import NamedTuple

CATEGORIES = ("name", "email", "phone", "ssn", "date", "zip", "address", "mrn",
              "account", "url", "ip", "id_number")

REVIEW_NOTE = ("Pattern matching does not guarantee de-identification: it misses names that "
               "are in no roster or name column, and identifiers with no fixed shape. A person "
               "must review the output before it is shared or used.")


class Hit(NamedTuple):
    category: str
    start: int
    end: int
    masked: str


# ── the patterns ─────────────────────────────────────────────────────────────────────────────

_MONTHS = ("jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
           "sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MON = r"(?:0?[1-9]|1[0-2])"
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_STATES = ("(?:AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|"
           "MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|PR)")

# In the order a tie is broken: an earlier pattern wins a span of the same length.
_PATTERNS: "list[tuple[str, re.Pattern]]" = [
    ("email", re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
                         r"\.[A-Za-z]{2,}\b")),
    ("url", re.compile(r"\b(?:https?://|www\.)[^\s<>\"']+[^\s<>\"'.,;:!?)]", re.IGNORECASE)),
    ("ssn", re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")),
    ("phone", re.compile(
        r"(?<![\w+])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\d-])"
        r"|(?<![\w+])\+1\d{10}(?!\d)")),
    ("ip", re.compile(rf"(?<![\d.]){_OCTET}\.{_OCTET}\.{_OCTET}\.{_OCTET}(?![\d.]|\.\d)")),
    ("date", re.compile(
        rf"(?<![\d/.-])\d{{4}}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?![\d-])"   # 2021-03-14
        rf"|(?<![\d/.-]){_MON}/{_DAY}/(?:\d{{4}}|\d{{2}})(?![\d/])"                   # 3/14/2021
        rf"|\b(?:{_MONTHS})\.?\s+{_DAY}(?:st|nd|rd|th)?,?\s+\d{{4}}\b"                # March 14, 2021
        rf"|\b{_DAY}\s+(?:{_MONTHS})\.?,?\s+\d{{4}}\b"                                # 14 March 2021
        rf"|\b(?:{_MONTHS})\.?,?\s+\d{{4}}\b",                                       # March 2021
        re.IGNORECASE)),
    # A bare five-digit number is as often an income or a count as a ZIP: in free text a ZIP
    # needs its context — a state code before it ("Ann Arbor, MI 48109") or the word zip /
    # postal. A column of ZIPs is found by its header (flag_columns). Group `v` is the span.
    ("zip", re.compile(
        rf"(?:(?<![A-Za-z])(?-i:{_STATES}),?\s+|\b(?:zip|postal)(?:\s*code)?\s*[:#]?\s*)"
        r"(?P<v>(?<![\d.,$-])\d{5}(?:-\d{4})?)(?![\d.,%]|-\d)", re.IGNORECASE)),
]


def _roster_patterns(roster) -> "list[re.Pattern]":
    """Each roster entry whole, and each of its words of two letters or more, matched as a
    capitalised word (a proper noun): 'Jane Smith' finds 'Jane Smith', 'Smith' and 'Jane' but
    not 'jane' in 'janeway' — longest first, so the full name wins over its parts."""
    words: set = set()
    for entry in roster or ():
        entry = " ".join(str(entry).split())
        if not entry:
            continue
        words.add(entry)
        words.update(w for w in re.split(r"[\s,]+", entry) if len(w.strip(".")) >= 2)
    out = []
    for w in sorted(words, key=len, reverse=True):
        pattern = r"\s+".join(re.escape(part) for part in w.split())
        out.append(re.compile(rf"(?<!\w)(?=(?-i:[A-Z])){pattern}(?!\w)", re.IGNORECASE))
    return out


def scan_text(text: str, *, roster: "set[str] | None" = None,
              extra_patterns: "dict[str, str] | None" = None) -> "list[Hit]":
    """Every identifier-like span in `text`, in order, no two overlapping (a longer span wins;
    on a tie the earlier category in the pattern list). Names come only from `roster`; mrn,
    account and id_number only from `extra_patterns` ({category: regex}). There is no NER
    model: a name in no roster is not found."""
    text = str(text or "")
    found: "list[tuple[int, int, str]]" = []
    patterns = list(_PATTERNS)
    for category, rx in (extra_patterns or {}).items():
        if category not in CATEGORIES:
            raise ValueError(f"unknown identifier category {category!r}; expected one of "
                             f"{', '.join(CATEGORIES)}")
        patterns.insert(0, (category, re.compile(rx)))
    patterns = [("name", rx) for rx in _roster_patterns(roster)] + patterns
    for rank, (category, rx) in enumerate(patterns):
        for m in rx.finditer(text):
            span = m.span("v") if "v" in rx.groupindex else m.span()
            if span[1] > span[0]:
                found.append((span[0], span[1], category, rank))
    # longest first, then the earlier pattern; keep each span that overlaps nothing kept
    found.sort(key=lambda f: (-(f[1] - f[0]), f[3], f[0]))
    kept: "list[tuple[int, int, str]]" = []
    for start, end, category, _rank in found:
        if all(end <= s or start >= e for s, e, _c in kept):
            kept.append((start, end, category))
    kept.sort()
    return [Hit(c, s, e, mask(text[s:e], c)) for s, e, c in kept]


# ── columns ──────────────────────────────────────────────────────────────────────────────────

def _header(name: str) -> str:
    """'First Name' -> 'first_name', 'E-mail' -> 'e_mail', 'DOB ' -> 'dob'."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


# (category, regex over the normalised header) — first match wins, so `email_address` is an
# email column and `ip_address` an ip column before either is taken for a street address.
_HEADERS = [
    ("email", r"(?:^|_)e_?mail(?:_|$)"),
    ("ip", r"^(?:ip|ip_?addr(?:ess)?|ipv4|client_ip|remote_ip)$"),
    ("url", r"(?:^|_)(?:url|website|web_?page|homepage)(?:_|$)"),
    ("ssn", r"(?:^|_)(?:ssn|social_security(?:_number|_no)?|soc_sec)(?:_|$)"),
    ("phone", r"(?:^|_)(?:phone|telephone|tel|mobile|cellphone|cell_phone|fax)(?:_|$)|^cell$"),
    ("date", r"(?:^|_)(?:dob|date_of_birth|birth_?date|birthday|birth_?dt|death_?date|"
             r"date_of_death|dod)(?:_|$)"),
    ("zip", r"(?:^|_)(?:zip|zipcode|zip_code|postal|postal_code|postcode)(?:_|$)"),
    ("address", r"(?:^|_)(?:address|addr|street|street_address|address_line_?\d?|"
                r"home_address|mailing_address)(?:_|$)"),
    ("mrn", r"(?:^|_)(?:mrn|medical_record(?:_number|_no|_num)?|med_rec_num)(?:_|$)"),
    ("account", r"(?:^|_)(?:account|acct)(?:_?(?:number|no|num|id))?$"),
    ("id_number", r"(?:^|_)(?:license|licence|passport|vin|serial_number|device_serial|"
                  r"certificate|health_plan|beneficiary|insurance_id|member_id|"
                  r"medicaid|medicare)(?:_|$)"),
    ("name", r"^(?:(?:full|first|last|given|family|middle|sur|f|l|patient|participant|"
             r"respondent|person|interviewer|subject|contact|parent|guardian|student|"
             r"maiden|preferred)_?)?name$|^(?:first|last|surname|forename|given_name)$|"
             r"^name_(?:first|last|full)$|"
             # a role that is a person: usually their name (over-flagging is the safe side)
             r"^(?:interviewer|clinician|physician|attending|caregiver|guardian|spouse|"
             r"next_of_kin|emergency_contact|referring_provider|pcp)$"),
]

# A column is flagged by its values only for categories whose shape is unambiguous. A column
# of five-digit numbers (incomes) or of dates (visit dates) is ordinary research data: those
# are flagged only by header (`zip`, `dob`).
_VALUE_CATEGORIES = ("email", "phone", "ssn", "url", "ip")


def flag_columns(columns: "list[str]", sample: "list[list[str]]") -> "dict[str, str]":
    """column -> category for columns that look like identifiers: by header (name, first/last
    name, dob, birth, mrn, ssn, phone, email, address, zip, …), or by 50% or more of the
    sampled non-empty cells holding an unambiguous identifier (email, phone, ssn, url, ip) —
    the whole cell, or most of it. `sample` is rows, each a list in `columns` order."""
    out: "dict[str, str]" = {}
    for i, col in enumerate(columns):
        h = _header(col)
        hit = next((cat for cat, rx in _HEADERS if re.search(rx, h)), None)
        if hit:
            out[col] = hit
            continue
        cells = [str(r[i]).strip() for r in sample if i < len(r) and r[i] is not None
                 and str(r[i]).strip() and str(r[i]).strip().lower() != "nan"]
        if not cells:
            continue
        counts: "dict[str, int]" = {}
        for cell in cells:
            for cat in {h.category for h in scan_text(cell) if h.category in _VALUE_CATEGORIES}:
                counts[cat] = counts.get(cat, 0) + 1
        if counts:
            cat, n = max(counts.items(), key=lambda kv: kv[1])
            if n * 2 >= len(cells):
                out[col] = cat
    return out


# ── masking ──────────────────────────────────────────────────────────────────────────────────

def _word_mask(word: str) -> str:
    """'Jane' -> 'J***'; digits are never kept."""
    if not word:
        return word
    first = word[0] if word[0].isalpha() else "*"
    return first + "*" * (len(word) - 1)


def mask(value: str, category: str) -> str:
    """A form of `value` that shows what kind of thing it is, never the thing:
    'Jane Smith' -> 'J*** S****'; '734-555-1234' -> '***-***-1234';
    'jane@umich.edu' -> 'j***@umich.edu'; a date -> 'YYYY-**-**' (the year kept);
    a ZIP -> its first three digits; an SSN, MRN, account or other number -> stars and at
    most its last two characters. Never returns `value` itself."""
    v = str(value)
    if category == "email" and "@" in v:
        local, _, domain = v.rpartition("@")
        out = (local[:1] or "*") + "***@" + domain
    elif category == "phone":
        digits = re.sub(r"\D", "", v)
        out = "***-***-" + digits[-4:] if len(digits) >= 4 else "***"
    elif category == "ssn":
        out = "***-**-****"
    elif category == "date":
        year = re.search(r"(?<!\d)(\d{4})(?!\d)", v)
        out = f"{year.group(1)}-**-**" if year else "****-**-**"
    elif category == "zip":
        digits = re.sub(r"\D", "", v)
        out = digits[:3] + "**" if len(digits) >= 5 else "*****"
    elif category == "ip":
        out = v.split(".", 1)[0] + ".***.***.***" if "." in v else "***"
    elif category == "url":
        scheme = re.match(r"(?i)(https?://|www\.)", v)
        out = (scheme.group(1).lower() if scheme else "") + "***"
    elif category in ("name", "address"):
        out = " ".join(_word_mask(w) for w in v.split())
    else:   # mrn, account, id_number, anything else: stars, the last two kept when long enough
        keep = v[-2:] if len(v) > 6 else ""
        out = "*" * max(3, len(v) - len(keep)) + keep
    if out == v or (len(v) > 3 and v in out):
        out = "*" * max(3, len(v))
    return out


def redact(text: str, hits: "list[Hit]", categories=None) -> str:
    """`text` with each hit (of `categories`, or all) replaced by `[CATEGORY]`."""
    out, at = [], 0
    for h in hits:
        if categories is not None and h.category not in categories:
            continue
        out.append(text[at:h.start])
        out.append(f"[{h.category.upper()}]")
        at = h.end
    out.append(text[at:])
    return "".join(out)


# ── a table, scanned ─────────────────────────────────────────────────────────────────────────

def scan_table(columns: "list[str]", rows: "list[list]", *, scan: "list[str] | None" = None,
               roster=None, extra_patterns=None, flagged: "dict[str, str] | None" = None,
               first: int = 5) -> dict:
    """Every hit in the `scan` columns (default: every column) of a table, summarised:
    {category: {count, rows, columns, first: [{row, column, masked}]}} — row numbers are
    1-based data rows (the header is not a row). A cell of a column in `flagged` counts as
    one hit of that column's category when nothing in it was found by pattern (a name column
    holds names no pattern sees). Values appear only masked."""
    cols = list(scan) if scan else list(columns)
    index = {c: columns.index(c) for c in cols}
    flagged = flagged or {}
    summary: "dict[str, dict]" = {}
    for r, row in enumerate(rows, start=1):
        for col in cols:
            i = index[col]
            cell = row[i] if i < len(row) else None
            if cell is None or not str(cell).strip() or str(cell).strip().lower() == "nan":
                continue
            text = str(cell)
            hits = scan_text(text, roster=roster, extra_patterns=extra_patterns)
            if not hits and col in flagged:
                cat = flagged[col]
                hits = [Hit(cat, 0, len(text), mask(text, cat))]
            for h in hits:
                s = summary.setdefault(h.category, {"count": 0, "rows": set(), "columns": {},
                                                    "first": []})
                s["count"] += 1
                s["rows"].add(r)
                s["columns"][col] = s["columns"].get(col, 0) + 1
                if len(s["first"]) < first:
                    s["first"].append({"row": r, "column": col, "masked": h.masked})
    return {cat: {"count": s["count"], "rows_affected": len(s["rows"]),
                  "rows": sorted(s["rows"]), "columns": s["columns"], "first": s["first"]}
            for cat, s in sorted(summary.items())}
