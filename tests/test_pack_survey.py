"""
The survey pack (packs/survey/) — offline, synthetic responses only.
"""

import pandas as pd
import pytest

from core import workspace
from stores import snapshots

KITS = {"codebook": ["load_codebook", "record_codes", "agreement", "code_frequencies"],
        "redact": ["scan_identifiers", "redact_file"]}
PLANTED = ["jane.doe@example.org", "734-555-0187", "(313) 555-0122", "123-45-6789",
           "Jane Doe", "Ann Arbor, MI 48109"]


@pytest.fixture
def ws(tmp_path, isolated_paths):
    root = tmp_path / "launch"
    root.mkdir()
    workspace.set_root(root)
    (root / "book.csv").write_text(
        "code,label,definition\nCOST,Cost,Money is a barrier\nTRUST_GOVT,Trust in government,"
        "Trust in government\nWAIT,Wait,Waiting too long\n", encoding="utf-8")
    pd.DataFrame({"id": [1, 2, 3, 4], "cohort": ["a", "a", "b", "b"],
                  "text": ["The copays got too expensive.", "I don’t trust the state.",
                           "I waited  three hours.", "My dog likes the park."]}).to_csv(
        root / "resp.csv", index=False)
    return root


def _call(name, **args):
    from tools.registry import all_by_name

    return all_by_name[name].invoke(args)


def _refused(name, **args) -> str:
    from tools.toolspec import ToolError

    with pytest.raises(ToolError) as exc:
        _call(name, **args)
    return str(exc.value)


def _record(assignments, **over):
    args = dict(responses_file="resp.csv", codebook_file="book.csv", id_column="id",
                text_column="text", out_file="coded.csv", assignments=assignments)
    args.update(over)
    return _call("record_codes", **args)


def test_the_pack_loads_off_by_default_and_the_base_prompt_does_not_move():
    import packs
    from core import messages
    from tools import registry, toolspec

    assert "survey" in packs.loaded()
    for key, names in KITS.items():
        assert toolspec.TOOLKITS[key].pack == "survey" and not registry.toolkit_on(key)
        assert [t.name for t in registry.toolkit_tools(key)] == names
        for n in names:
            assert n in toolspec.TOOLKITS[key].prompt and n not in messages._AGENT_SYS
    assert {n for n in sum(KITS.values(), []) if registry.DECLARED_RISK[n] == "side_effecting"} \
        == {"record_codes", "redact_file"}
    assert "load_codebook" in toolspec._UNTRUSTED


# ── load_codebook ────────────────────────────────────────────────────────────────────────────


def test_each_codebook_problem_is_detected_and_it_still_loads(ws):
    (ws / "bad.csv").write_text(
        "code,label,definition,parent\nA,a,def,\nA,again,def,\nB,b,,\nC,c,def,ZZ\nc ,c2,def,\n",
        encoding="utf-8")
    out = _call("load_codebook", file_path="bad.csv")
    assert out["codes"] == 5
    probs = "\n".join(out["problems"])
    assert "duplicate code 'A'" in probs
    assert "B: empty definition" in probs
    assert "C: parent 'ZZ' is not a code" in probs
    assert "differ only by case or spaces" in probs


def test_a_markdown_codebook_loads(ws):
    (ws / "book.md").write_text("| code | label | definition |\n|---|---|---|\n"
                                "| COST | Cost | Money |\n| WAIT | Wait | Time |\n")
    assert [b["code"] for b in _call("load_codebook", file_path="book.md")["codebook"]] == \
        ["COST", "WAIT"]


def test_a_file_with_no_code_column_names_its_columns(ws):
    (ws / "x.csv").write_text("label,definition\na,b\n")
    assert "its columns are label, definition" in _refused("load_codebook", file_path="x.csv")


# ── record_codes ─────────────────────────────────────────────────────────────────────────────


def test_record_codes_rejects_unknown_codes_paraphrases_and_ids_and_writes_the_rest(ws):
    out = _record([
        {"id": 1, "codes": ["COST"], "quote": "copays got too expensive", "confidence": "high"},
        {"id": 2, "codes": ["TRUST_GOV"], "quote": "trust the state", "confidence": "high"},
        {"id": 3, "codes": ["WAIT"], "quote": "I waited for hours", "confidence": "high"},
        {"id": 9, "codes": ["WAIT"], "quote": "x", "confidence": "high"},
        {"id": 4, "codes": ["COST"], "quote": "dog", "confidence": "sure"},
    ])
    reasons = {r["id"]: r["reason"] for r in out["rejected"]}
    assert reasons["2"] == "code 'TRUST_GOV' is not in the codebook — closest: TRUST_GOVT"
    assert reasons["3"].startswith("quote not found in response 3")
    assert "id '9' is not in resp.csv" in reasons["9"]
    assert "confidence must be high, medium or low" in reasons["4"]
    assert out["written"] == 1 and out["progress"] == "1 of 4 responses coded by herth"
    coded = pd.read_csv(ws / "coded.csv", dtype=str)
    assert list(coded.columns) == ["id", "codes", "quote", "confidence", "coder", "coded_at",
                                   "needs_review"]
    assert coded.loc[0, "codes"] == "COST" and coded.loc[0, "needs_review"] == "False"


def test_curly_and_straight_quotes_and_spacing_are_forgiven(ws):
    out = _record([{"id": 2, "codes": ["TRUST_GOVT"], "quote": "I don't trust the state",
                    "confidence": "medium"},
                   {"id": 3, "codes": ["WAIT"], "quote": "I waited three hours",
                    "confidence": "high"}])
    assert out["written"] == 2 and out["rejected"] == []


def test_recoding_replaces_the_row_and_progress_counts_ids(ws):
    _record([{"id": 1, "codes": ["COST"], "quote": "too expensive", "confidence": "low"}])
    out = _record([{"id": 1, "codes": ["COST"], "quote": "too expensive", "confidence": "high"},
                   {"id": 4, "codes": [], "quote": "", "confidence": "medium"}])
    coded = pd.read_csv(ws / "coded.csv", dtype=str, keep_default_na=False)
    assert len(coded) == 2 and coded.loc[coded.id == "1", "confidence"].item() == "high"
    assert out["replaced"] == 1 and out["needs_review"] == ["4"]
    assert out["progress"] == "2 of 4 responses coded by herth"
    other = _record([{"id": 1, "codes": ["COST"], "quote": "too expensive",
                      "confidence": "high"}], coder="maria")
    assert len(pd.read_csv(ws / "coded.csv")) == 3 and other["progress"].startswith("1 of 4")


def test_the_redacted_first_gate_names_the_category_never_the_value(ws, monkeypatch):
    pd.DataFrame({"id": [1, 2], "text": ["write me at jane.doe@example.org", "fine"]}).to_csv(
        ws / "raw.csv", index=False)
    said = _refused("record_codes", responses_file="raw.csv", codebook_file="book.csv",
                    id_column="id", text_column="text", out_file="c.csv",
                    assignments=[{"id": 2, "codes": [], "quote": "", "confidence": "low"}])
    assert "email (1 row)" in said and "redact_file" in said
    assert "jane.doe@example.org" not in said and not (ws / "c.csv").exists()
    from config import get_config

    monkeypatch.setitem(get_config()._data, "packs", {"survey": {"require_redacted": False}})
    assert _call("record_codes", responses_file="raw.csv", codebook_file="book.csv",
                 id_column="id", text_column="text", out_file="c.csv",
                 assignments=[{"id": 2, "codes": [], "quote": "", "confidence": "low"}]
                 )["written"] == 1


def test_record_codes_never_writes_over_its_inputs(ws):
    said = _refused("record_codes", responses_file="resp.csv", codebook_file="book.csv",
                    id_column="id", text_column="text", out_file="resp.csv",
                    assignments=[{"id": 1, "codes": [], "quote": "", "confidence": "low"}])
    assert "never overwrites" in said


# ── agreement and frequencies ────────────────────────────────────────────────────────────────


def _coders(ws, pattern_a, pattern_b, extra_a=0):
    a = ["id,codes"] + [f"{i},{'TRUST' if x else ''}" for i, x in enumerate(pattern_a, 1)]
    b = ["id,codes"] + [f"{i},{'TRUST' if x else ''}" for i, x in enumerate(pattern_b, 1)]
    a += [f"{900 + i}," for i in range(extra_a)]
    (ws / "a.csv").write_text("\n".join(a) + "\n")
    (ws / "b.csv").write_text("\n".join(b) + "\n")


def test_kappa_is_0_4_on_the_standard_example_and_1_on_identical_files(ws):
    a = [1] * 20 + [0] * 15 + [1] * 5 + [0] * 10
    b = [1] * 20 + [0] * 15 + [0] * 5 + [1] * 10
    _coders(ws, a, b, extra_a=3)
    out = _call("agreement", file_a="a.csv", file_b="b.csv")
    t = out["per_code"]["TRUST"]
    assert (t["both_yes"], t["both_no"], t["a_only"], t["b_only"]) == (20, 15, 5, 10)
    assert t["kappa"] == 0.4 and t["percent_agreement"] == 70
    assert "po = (both yes + both no) / n = (20 + 15) / 50 = 0.7" in t["work"]
    assert out["only_in_a"] == 3 and out["low_agreement"] == ["TRUST"]
    _coders(ws, a, a)
    assert _call("agreement", file_a="a.csv", file_b="b.csv")["per_code"]["TRUST"]["kappa"] == 1


def test_code_frequencies_counts_and_crosstabs_with_counts_behind_each_pct(ws):
    _record([{"id": 1, "codes": ["COST"], "quote": "too expensive", "confidence": "high"},
             {"id": 3, "codes": ["WAIT", "COST"], "quote": "waited", "confidence": "high"},
             {"id": 4, "codes": [], "quote": "", "confidence": "low"}])
    out = _call("code_frequencies", coded_file="coded.csv")
    assert out["codes"]["COST"] == {"count": 2, "pct": 66.7}
    assert out["codes"]["(no code)"]["count"] == 1
    x = _call("code_frequencies", coded_file="coded.csv", responses_file="resp.csv", by="cohort")
    assert x["crosstab"]["a"] == {"responses": 1, "codes": {"COST": {"count": 1, "pct": 100}}}
    assert x["crosstab"]["b"]["codes"]["WAIT"] == {"count": 1, "pct": 50}


# ── scan_identifiers and redact_file ─────────────────────────────────────────────────────────


@pytest.fixture
def raw(ws):
    pd.DataFrame({
        "id": [1, 2, 3, 4],
        "interviewer": ["Jane Doe", "Jane Doe", "Bo Li", "Bo Li"],
        "answer": ["email jane.doe@example.org please", "call 734-555-0187 or (313) 555-0122",
                   "my ssn is 123-45-6789", "I live in Ann Arbor, MI 48109"],
    }).to_csv(ws / "raw.csv", index=False)
    return "raw.csv"


def test_scan_identifiers_reports_masked_counts_and_never_a_value(raw):
    out = _call("scan_identifiers", file_path=raw)
    assert out["found"]["phone"]["count"] == 2 and out["found"]["email"]["count"] == 1
    assert out["found"]["name"]["columns"] == {"interviewer": 4}
    assert "does not guarantee de-identification" in out["note"]
    for v in PLANTED:
        assert v not in repr(out), v


def test_redact_file_writes_a_copy_and_report_leaves_the_source_and_undoes(raw, ws):
    before = (ws / raw).read_bytes()
    snapshots.begin_turn("redact")
    out = _call("redact_file", file_path=raw, out_file="clean.csv")
    clean = (ws / "clean.csv").read_text()
    report = (ws / "clean.redaction-report.md").read_text()
    for v in PLANTED:
        assert v not in clean and v not in report and v not in repr(out), v
    assert "[EMAIL]" in clean and "[PHONE]" in clean and "[SSN]" in clean and "[NAME]" in clean
    assert "- phone: 2" in report and "## Rows changed (4)" in report
    assert (ws / raw).read_bytes() == before
    assert "Review" in out["note"]
    snapshots.undo_last()
    assert not (ws / "clean.csv").exists() and not (ws / "clean.redaction-report.md").exists()


def test_redact_file_by_category_and_never_over_the_source(raw, ws):
    _call("redact_file", file_path=raw, out_file="p.csv", categories="phone")
    text = (ws / "p.csv").read_text()
    assert "[PHONE]" in text and "jane.doe@example.org" in text
    assert "never overwrites" in _refused("redact_file", file_path=raw, out_file=raw)
    assert "unknown categories" in _refused("redact_file", file_path=raw, out_file="q.csv",
                                            categories="faces")
