"""
The clinical pack (packs/clinical/) — offline, synthetic data only: no real patient data in
any fixture or test.
"""

import os

import pandas as pd
import pytest

from core import workspace
from stores import snapshots

KITS = {"extract": ["profile_extract", "data_dictionary"], "phiscan": ["phi_scan"],
        "dataguard": ["check_location"]}

# every identifier planted in the synthetic file below — none may appear in any tool output
PLANTED = ["Jane Q Doe", "Robert Smith", "734-555-0142", "(313) 555-0199", "jdoe@example.org",
           "123-45-6789", "1957-03-14", "4 Elm Street", "48109", "MRN00123456"]


@pytest.fixture
def ws(tmp_path, isolated_paths):
    root = tmp_path / "launch"
    root.mkdir()
    workspace.set_root(root)
    return root


@pytest.fixture
def extract(ws):
    rows = []
    for i in range(24):
        rows.append({
            "patient_id": f"P{i % 6:03d}", "encounter_id": f"E{100 + i}",
            "patient_name": ["Jane Q Doe", "Robert Smith"][i % 2] if i < 4 else f"Pat {i}",
            "dob": "1957-03-14" if i == 0 else f"19{40 + i}-01-0{1 + i % 9}",
            "zip": "48109" if i == 0 else f"4810{i % 10}",
            "address": "4 Elm Street" if i == 0 else f"{i} Oak Ave",
            "mrn": "MRN00123456" if i == 0 else f"MRN00{200000 + i}",
            "encounter_date": f"2023-0{1 + i % 9}-1{i % 9}",
            "dx_code": "E1I.9" if i == 5 else ["E11.9", "I10", "J45.909"][i % 3],
            "loinc": "2345-7", "lab_name": "glucose" if i < 12 else "potassium",
            "lab_value": "hemolyzed" if i == 13 else str(90 + i if i < 10 else (5.2 if i < 12 else 4.1)),
            "lab_unit": "mg/dL" if i < 10 else "mmol/L",
            "age": 92 if i == 1 else 50 + i,
            "notes": {0: "call 734-555-0142 or (313) 555-0199", 1: "email jdoe@example.org",
                      2: "ssn 123-45-6789 on file", 3: "Robert Smith asked about results"}.get(i, "stable"),
        })
    pd.DataFrame(rows).to_csv(ws / "extract.csv", index=False)
    (ws / "roster.txt").write_text("Robert Smith\n", encoding="utf-8")
    return "extract.csv"


def _call(name, **args):
    from tools.registry import all_by_name

    return all_by_name[name].invoke(args)


def _refused(name, **args) -> str:
    from tools.toolspec import ToolError

    with pytest.raises(ToolError) as exc:
        _call(name, **args)
    return str(exc.value)


def test_the_pack_loads_off_by_default_and_the_base_prompt_does_not_move():
    import packs
    from core import messages
    from tools import registry, toolspec

    assert "clinical" in packs.loaded()
    for key, names in KITS.items():
        assert toolspec.TOOLKITS[key].pack == "clinical" and not registry.toolkit_on(key)
        assert [t.name for t in registry.toolkit_tools(key)] == names
        for n in names:
            assert n in toolspec.TOOLKITS[key].prompt and n not in messages._AGENT_SYS
    assert registry.DECLARED_RISK["data_dictionary"] == "side_effecting"
    assert "profile_extract" in toolspec._UNTRUSTED


# ── shapes ───────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("code", ["E11.9", "E119", "I10", "J45.909", "F32.A", "Z00.00",
                                  "S72.001A", "O9A.1"])
def test_icd10_shape_accepts(code):
    from packs.clinical.extract import ICD10
    assert ICD10.match(code)


@pytest.mark.parametrize("code", ["E1I.9", "e11.9", "1E11", "E1", "E11.12345", "U07.1",
                                  "E11..9", "250.00", "EE1.9"])
def test_icd10_shape_refuses_near_misses(code):
    from packs.clinical.extract import ICD10
    assert not ICD10.match(code)


@pytest.mark.parametrize("code, ok", [("2345-7", True), ("1-8", True), ("12345-6", True),
                                      ("2345-77", False), ("123456-7", False), ("2345", False),
                                      ("2345-X", False)])
def test_loinc_shape(code, ok):
    from packs.clinical.extract import LOINC
    assert bool(LOINC.match(code)) is ok


@pytest.mark.parametrize("code, ok", [("99213", True), ("0001U", True), ("9921", False),
                                      ("992134", False), ("9921u", False), ("A0001", False)])
def test_cpt_shape(code, ok):
    from packs.clinical.extract import CPT
    assert bool(CPT.match(code)) is ok


# ── profile_extract ──────────────────────────────────────────────────────────────────────────


def test_profile_extract_finds_codes_mixed_units_and_keys(extract):
    out = _call("profile_extract", file_path=extract)
    codes = {c["column"]: c for c in out["codes"]}
    assert codes["dx_code"]["system"] == "ICD-10-CM" and codes["dx_code"]["malformed"] == 1
    assert codes["loinc"]["system"] == "LOINC" and codes["loinc"]["malformed"] == 0
    assert out["labs"]["mixed_units"] == ["glucose: mg/dL, mmol/L"]
    assert out["labs"]["tests"]["potassium"]["non_numeric"] == {"hemolyzed": 1}
    assert out["rows_per_patient"] == {"column": "patient_id", "patients": 6, "min": 4,
                                       "median": 4, "max": 4}
    assert out["duplicate_encounter_ids"]["duplicates"] == 0
    enc = next(d for d in out["dates"] if d["column"] == "encounter_date")
    assert enc["range"] == "2023 – 2023"
    for col in ("patient_name", "dob", "zip", "address", "mrn"):
        assert col in out["identifier_columns"], col


def test_a_future_date_gives_a_labelled_hint(ws):
    pd.DataFrame({"visit_date": ["2099-01-0%d" % (1 + i % 9) for i in range(25)]}).to_csv(
        ws / "f.csv", index=False)
    hint = _call("profile_extract", file_path="f.csv")["dates"][0]["shift_hint"]
    assert "in the future" in hint and "a hint, not a finding" in hint


# ── no planted identifier reaches any output ────────────────────────────────────────────────


def test_no_planted_identifier_appears_in_any_tool_output(extract, ws):
    outputs = [
        _call("profile_extract", file_path=extract),
        _call("phi_scan", file_path=extract),
        _call("phi_scan", file_path=extract, columns="notes", roster_file="roster.txt"),
        _call("data_dictionary", file_path=extract, out_file="dict.md"),
        _call("data_dictionary", file_path=extract, out_file="dict.csv"),
    ]
    texts = [repr(o) for o in outputs]
    texts += [(ws / "dict.md").read_text(), (ws / "dict.csv").read_text()]
    for text in texts:
        for value in PLANTED:
            assert value not in text, value


# ── phi_scan ─────────────────────────────────────────────────────────────────────────────────


def test_phi_scan_reports_by_safe_harbor_category_and_says_who_decides(extract):
    out = _call("phi_scan", file_path=extract, roster_file="roster.txt")
    cats = {c["category"]: c for c in out["safe_harbor"]}
    assert len(cats) == 18
    assert cats["telephone numbers"]["status"] == "found"
    assert cats["telephone numbers"]["phone"]["count"] == 2
    assert cats["email addresses"]["status"] == "found"
    assert cats["Social Security numbers"]["status"] == "found"
    assert cats["names"]["status"] == "found"
    dates = cats["dates (except year) directly related to an individual, and ages over 89"]
    assert dates["ages_over_89"] == {"age": 1}
    assert cats["web URLs"]["status"] == "not found"
    for label in ("biometric identifiers (finger and voice prints)",
                  "full-face photographs and comparable images",
                  "any other unique identifying number, characteristic or code"):
        assert cats[label]["status"] == "cannot be checked by pattern"
    assert out["note"].endswith("that determination belongs to your IRB and the Data Office.")


def test_phi_scan_on_one_column_and_a_configured_mrn_pattern(extract, monkeypatch):
    from config import get_config

    monkeypatch.setitem(get_config()._data, "packs",
                        {"clinical": {"mrn_pattern": r"\bMRN\d{8}\b"}})
    pd.DataFrame({"notes": ["see MRN00123456 for history", "fine"]}).to_csv(
        workspace.root() / "n.csv", index=False)
    out = _call("phi_scan", file_path="n.csv")
    mrn = next(c for c in out["safe_harbor"] if c["category"] == "medical record numbers")
    assert mrn["status"] == "found" and mrn["mrn"]["count"] == 1
    assert "MRN00123456" not in repr(out)


# ── check_location and the hook ──────────────────────────────────────────────────────────────


def _approve(monkeypatch, **dirs):
    from config import get_config

    monkeypatch.setitem(get_config()._data, "packs", {"clinical": {"approved_dirs": dirs}})


def test_nothing_configured_is_never_allowed(ws):
    out = _call("check_location", path=str(ws))
    assert out["allowed"] is False and "nothing is configured" in out["rule"]


def test_a_path_inside_an_approved_folder_is_allowed(ws, tmp_path, monkeypatch):
    safe = tmp_path / "turbo" / "phi"
    safe.mkdir(parents=True)
    _approve(monkeypatch, phi=[str(safe)])
    out = _call("check_location", path=str(safe / "sub" / "extract.csv"))
    assert out["allowed"] is True and out["approved_folder"].endswith("turbo/phi")
    out = _call("check_location", path=str(safe / ".." / "elsewhere.csv"))
    assert out["allowed"] is False
    assert _call("check_location", path=str(safe), data_class="deidentified")["allowed"] is False


def test_a_symlink_that_escapes_an_approved_folder_is_refused(ws, tmp_path, monkeypatch):
    safe = tmp_path / "approved"
    outside = tmp_path / "outside"
    safe.mkdir()
    outside.mkdir()
    os.symlink(outside, safe / "link")
    _approve(monkeypatch, phi=[str(safe)])
    out = _call("check_location", path=str(safe / "link" / "x.csv"))
    assert out["allowed"] is False


def test_the_guard_hook_exits_non_zero_outside_approved_folders(ws, tmp_path, monkeypatch, capsys):
    from packs.clinical import guard_hook

    safe = tmp_path / "approved"
    safe.mkdir()
    _approve(monkeypatch, phi=[str(safe)])
    monkeypatch.setenv("SATURN_FILE", str(tmp_path / "Desktop" / "extract.csv"))
    assert guard_hook.main(["--class", "phi"]) == 1
    assert "not approved for phi data" in capsys.readouterr().err
    monkeypatch.setenv("SATURN_FILE", str(safe / "extract.csv"))
    assert guard_hook.main(["--class", "phi"]) == 0
    monkeypatch.setenv("SATURN_FILE", str(tmp_path / "Desktop" / "notes.md"))
    assert guard_hook.main([]) == 0                     # not a data file
    assert guard_hook.main(["--all"]) == 1


def test_the_guard_hook_blocks_a_real_write_through_core_hooks(ws, tmp_path, monkeypatch):
    """End to end: the hook in ~/.saturn/hooks.yaml refuses write_file outside the folder."""
    import sys

    from core import hooks
    from tools.files import write_file

    _approve(monkeypatch, phi=[str(tmp_path / "approved")])
    monkeypatch.setattr(hooks, "hooks_path", lambda: tmp_path / "hooks.yaml")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = tmp_path / "saturn_home"
    (tmp_path / "hooks.yaml").write_text(
        "before-write:\n"
        f"  - command: cd {repo} && {sys.executable} -m packs.clinical.guard_hook --class phi\n"
        "    timeout: 30\n", encoding="utf-8")
    from config import get_config
    # the hook runs in its own process with the real config; give it this test's setting
    cfg.mkdir()
    (cfg / "config.yaml").write_text(
        f"packs:\n  clinical:\n    approved_dirs:\n      phi: ['{tmp_path / 'approved'}']\n",
        encoding="utf-8")
    monkeypatch.setenv("SATURN_HOME", str(cfg))
    with pytest.raises(PermissionError, match="clinical data guard"):
        write_file.invoke({"file_path": "out.csv", "content": "a,b\n"})
    assert not (ws / "out.csv").exists()
    assert get_config() is not None


# ── data_dictionary ──────────────────────────────────────────────────────────────────────────


def test_data_dictionary_withholds_flagged_columns_and_undoes(extract, ws):
    before = (ws / extract).read_bytes()
    snapshots.begin_turn("dict")
    out = _call("data_dictionary", file_path=extract, out_file="dict.md")
    text = (ws / "dict.md").read_text()
    assert "| patient_name | identifier | 0 | withheld (looks like name) |" in text
    assert "| dx_code |" in text and "ICD-10-CM" in text and "| description |" in text
    assert set(out["withheld"]) >= {"patient_name", "dob", "zip", "address", "mrn"}
    assert (ws / extract).read_bytes() == before
    snapshots.undo_last()
    assert not (ws / "dict.md").exists()


def test_data_dictionary_never_overwrites_the_extract(extract, ws):
    assert "never overwrites" in _refused("data_dictionary", file_path=extract,
                                          out_file=extract)
