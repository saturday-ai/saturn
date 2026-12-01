"""
packs/_common/identifiers.py — the shared identifier finder and masker every research-data
pack tool goes through (MDS/00-README.md, "Shared module").
"""

import pytest

from packs._common import identifiers as ids


def _cats(text, **kw):
    return [(h.category, text[h.start:h.end]) for h in ids.scan_text(text, **kw)]


@pytest.mark.parametrize("category, text, value", [
    ("email", "write to jane.doe@umich.edu today", "jane.doe@umich.edu"),
    ("phone", "call 734-555-1234 now", "734-555-1234"),
    ("phone", "call (734) 555-1234 now", "(734) 555-1234"),
    ("phone", "call +1 734.555.1234 now", "+1 734.555.1234"),
    ("phone", "call 1-734-555-1234 now", "1-734-555-1234"),
    ("phone", "call 734 555 1234 now", "734 555 1234"),
    ("phone", "call +17345551234 now", "+17345551234"),
    ("ssn", "ssn 123-45-6789 on file", "123-45-6789"),
    ("date", "seen 2021-03-14 again", "2021-03-14"),
    ("date", "seen 3/14/2021 again", "3/14/2021"),
    ("date", "seen March 14, 2021 again", "March 14, 2021"),
    ("date", "seen 14 Mar 2021 again", "14 Mar 2021"),
    ("date", "since May 2020 only", "May 2020"),
    ("zip", "Ann Arbor, MI 48109 is home", "48109"),
    ("zip", "zip code: 48109-1234 is home", "48109-1234"),
    ("url", "see https://example.org/people/jane for more", "https://example.org/people/jane"),
    ("url", "see www.example.org.", "www.example.org"),
    ("ip", "from 192.168.10.20 at noon", "192.168.10.20"),
])
def test_every_category_is_found_in_a_positive_example(category, text, value):
    assert (category, value) in _cats(text)


def test_names_come_from_the_roster_whole_or_by_part_and_only_capitalised():
    text = "Jane Smith met Dr. Smith; jane's janeway smithy"
    got = _cats(text, roster={"Jane Smith"})
    assert got == [("name", "Jane Smith"), ("name", "Smith")]
    assert _cats("Jane Smith said hi") == []           # no roster, no names


def test_mrn_and_account_come_only_from_extra_patterns():
    text = "MRN 00123456 and acct AC-99812"
    assert _cats(text) == []
    got = _cats(text, extra_patterns={"mrn": r"\b\d{8}\b", "account": r"\bAC-\d{5}\b"})
    assert got == [("mrn", "00123456"), ("account", "AC-99812")]
    with pytest.raises(ValueError, match="unknown identifier category"):
        ids.scan_text("x", extra_patterns={"badge": r"x"})


@pytest.mark.parametrize("text", [
    "version 1.2.3 shipped",          # a version number
    "pH was 7.4 and Na 140",          # lab values
    "back in 2021 only",              # a year alone
    "income 45000 dollars",           # a bare five-digit number is not a ZIP
    "ratio 12345.6 measured",
    "run 3.14159 then 10.0.0",
    "item 1234-5678 shipped",
    "from 999.1.1.1",                 # not an IPv4 octet
    "the 13/45/2021 typo",            # not a month / day
])
def test_no_category_is_found_in_a_near_miss(text):
    assert _cats(text) == [], text


@pytest.mark.parametrize("value, category, masked", [
    ("Jane Smith", "name", "J*** S****"),
    ("734-555-1234", "phone", "***-***-1234"),
    ("jane@umich.edu", "email", "j***@umich.edu"),
    ("2021-03-14", "date", "2021-**-**"),
    ("March 14, 2021", "date", "2021-**-**"),
    ("123-45-6789", "ssn", "***-**-****"),
    ("48109", "zip", "481**"),
    ("192.168.1.20", "ip", "192.***.***.***"),
    ("https://example.org/jane", "url", "https://***"),
    ("00123456", "mrn", "******56"),
])
def test_masking_keeps_the_kind_never_the_value(value, category, masked):
    assert ids.mask(value, category) == masked
    assert value not in ids.mask(value, category)


@pytest.mark.parametrize("value", ["A", "Al", "123", "x@y.io", "1", "Bo Li", "MI", "2021"])
@pytest.mark.parametrize("category", ids.CATEGORIES)
def test_masking_never_returns_the_full_value(value, category):
    out = ids.mask(value, category)
    assert out != value
    if len(value) > 3:
        assert value not in out


def test_flag_columns_by_header():
    cols = ["First Name", "LastName", "E-mail", "Phone Number", "DOB", "zip_code", "MRN",
            "Street Address", "SSN", "Interviewer", "lab_name", "test_name", "cell_type",
            "income", "visit_date"]
    got = ids.flag_columns(cols, [])
    assert got == {"First Name": "name", "LastName": "name", "E-mail": "email",
                   "Phone Number": "phone", "DOB": "date", "zip_code": "zip", "MRN": "mrn",
                   "Street Address": "address", "SSN": "ssn", "Interviewer": "name"}


def test_flag_columns_by_values_needs_half_the_cells():
    cols = ["contact", "notes", "income", "visit"]
    rows = [["a@b.com", "fine", "45000", "2021-01-01"],
            ["c@d.org", "", "52000", "2021-02-01"],
            ["", "call 734-555-1234", "61000", "2021-03-01"],
            ["e@f.net", "ok", "70000", "2021-04-01"]]
    assert ids.flag_columns(cols, rows) == {"contact": "email"}


def test_redact_replaces_each_hit_with_its_category():
    text = "Mail jane@x.org or call 734-555-1234."
    hits = ids.scan_text(text)
    assert ids.redact(text, hits) == "Mail [EMAIL] or call [PHONE]."
    assert ids.redact(text, hits, {"phone"}) == "Mail jane@x.org or call [PHONE]."


def test_scan_table_summarises_masked_and_counts_a_flagged_column():
    cols = ["id", "name", "comment"]
    rows = [[1, "Jane Smith", "reach me at jane@x.org"], [2, "Bo Li", "no thanks"],
            [3, "", "call 734-555-1234 or 734-555-9999"]]
    out = ids.scan_table(cols, rows, flagged={"name": "name"})
    assert out["email"]["count"] == 1 and out["email"]["rows"] == [1]
    assert out["phone"]["count"] == 2 and out["phone"]["rows_affected"] == 1
    assert out["name"]["count"] == 2 and out["name"]["columns"] == {"name": 2}
    text = repr(out)
    for planted in ("Jane Smith", "Bo Li", "jane@x.org", "734-555-1234", "734-555-9999"):
        assert planted not in text
