"""
The stats pack (packs/stats/) — offline. The numbers are checked against scipy / statsmodels
called directly (a wiring check); the independent check is the bench (packs/stats/bench.py).
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from core import workspace
from stores import snapshots

TOOLKITS = {"datasets": ["profile_dataset"],
            "stats": ["compare_groups", "correlate", "regression", "weighted_estimate"],
            "power": ["sample_size", "power_for_n"],
            "consultprep": ["consult_prep"]}


@pytest.fixture
def ws(tmp_path, isolated_paths):
    root = tmp_path / "launch"
    root.mkdir()
    workspace.set_root(root)
    return root


def _call(name, **args):
    from tools.registry import all_by_name

    return all_by_name[name].invoke(args)


def _refused(name, **args) -> str:
    from tools.toolspec import ToolError

    with pytest.raises(ToolError) as exc:
        _call(name, **args)
    return str(exc.value)


def _write(root, name, df: pd.DataFrame) -> str:
    df.to_csv(root / name, index=False)
    return name


# ── loading ──────────────────────────────────────────────────────────────────────────────────


def test_the_pack_loads_its_four_toolkits_off_by_default():
    import packs
    from tools import registry, toolspec

    assert "stats" in packs.loaded() and packs.problems() == []
    for key, names in TOOLKITS.items():
        assert toolspec.TOOLKITS[key].pack == "stats"
        assert [t.name for t in registry.toolkit_tools(key)] == names
        assert not registry.toolkit_on(key)
        assert not set(names) & set(registry.tools_by_name)
    assert registry.DECLARED_RISK["consult_prep"] == "side_effecting"
    assert all(registry.DECLARED_RISK[n] == "read_only"
               for k, ns in TOOLKITS.items() if k != "consultprep" for n in ns)
    assert "profile_dataset" in toolspec._UNTRUSTED


def test_the_base_prompt_is_unchanged_while_the_pack_is_off():
    from core import messages

    assert messages.agent_sys_msg().content == messages._AGENT_SYS
    for names in TOOLKITS.values():
        for n in names:
            assert n not in messages._AGENT_SYS


def test_each_prompt_line_is_one_line_and_names_its_tools():
    from tools import toolspec

    for key, names in TOOLKITS.items():
        line = toolspec.TOOLKITS[key].prompt
        assert line.startswith("- ") and "\n" not in line
        for n in names:
            assert n in line


# ── compare_groups: the rules ────────────────────────────────────────────────────────────────


def _two(root, a, b, name="two.csv"):
    df = pd.DataFrame({"group": ["A"] * len(a) + ["B"] * len(b), "score": list(a) + list(b)})
    return _write(root, name, df)


def test_two_numeric_groups_get_welch_matching_scipy(ws):
    a, b = [10, 12, 14, 16, 18], [16, 18, 20, 22, 24, 26, 28]
    out = _call("compare_groups", file_path=_two(ws, a, b), outcome="score", group="group")
    t, p = st.ttest_ind(a, b, equal_var=False)
    assert out["test"] == "Welch's two-sample t-test"
    assert out["statistic"]["t"] == pytest.approx(t, rel=1e-3)
    assert out["statistic"]["df"] == pytest.approx(9.966, abs=0.01)
    assert out["also"]["U"] == st.mannwhitneyu(a, b).statistic
    assert out["effect_size"]["name"] == "Hedges' g" and len(out["effect_size"]["ci95"]) == 2
    assert "t.test(score ~ group" in out["code_r"] and "ttest_ind" in out["code_python"]
    assert {a["check"].split(" (")[0] for a in out["assumptions"]} >= {
        "normality of A", "normality of B", "variance ratio"}


def test_paired_gets_a_paired_t_and_drops_unmatched_ids(ws):
    df = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 7],
                       "time": ["pre"] * 6 + ["post"] * 6,
                       "score": [5, 6, 7, 8, 9, 3, 7, 7, 10, 9, 12, 4]})
    out = _call("compare_groups", file_path=_write(ws, "p.csv", df), outcome="score",
                group="time", paired=True, id_column="id")
    pre, post = [5, 6, 7, 8, 9], [7, 7, 10, 9, 12]
    t, _ = st.ttest_rel(post, pre)
    assert out["test"] == "paired t-test" and out["pairs"] == 5
    assert out["unmatched_ids_dropped"] == 2
    assert abs(out["statistic"]["t"]) == pytest.approx(abs(t), rel=1e-3)


def test_a_duplicate_id_within_a_group_is_refused(ws):
    df = pd.DataFrame({"id": [1, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
                       "time": ["pre"] * 6 + ["post"] * 5,
                       "score": range(11)})
    said = _refused("compare_groups", file_path=_write(ws, "d.csv", df), outcome="score",
                    group="time", paired=True, id_column="id")
    assert "repeats within a group" in said


def test_three_groups_get_welch_anova_matching_statsmodels(ws):
    from statsmodels.stats.oneway import anova_oneway

    rng = np.random.default_rng(1)
    g = {k: rng.normal(m, s, 12).round(2) for k, m, s in (("a", 0, 1), ("b", 1, 2), ("c", 2, 1))}
    df = pd.DataFrame({"grp": np.repeat(list(g), 12), "y": np.concatenate(list(g.values()))})
    out = _call("compare_groups", file_path=_write(ws, "three.csv", df), outcome="y", group="grp")
    ref = anova_oneway(list(g.values()), use_var="unequal")
    assert out["test"] == "Welch's one-way ANOVA"
    assert out["statistic"]["F"] == pytest.approx(ref.statistic, rel=1e-3)
    assert out["also"]["H"] == pytest.approx(st.kruskal(*g.values()).statistic, rel=1e-3)
    assert out["effect_size"]["name"].startswith("omega squared")
    assert "oneway.test" in out["code_r"]


def test_a_categorical_outcome_gets_chi_square_matching_scipy(ws):
    rows = [("A", "yes")] * 28 + [("A", "no")] * 12 + [("B", "yes")] * 20 + \
           [("B", "no")] * 20 + [("C", "yes")] * 12 + [("C", "no")] * 28
    df = pd.DataFrame(rows, columns=["cohort", "pref"])
    out = _call("compare_groups", file_path=_write(ws, "c.csv", df), outcome="pref",
                group="cohort")
    assert out["test"] == "chi-square test of independence"
    assert out["statistic"]["X2"] == pytest.approx(12.8) and out["statistic"]["df"] == 2
    assert out["effect_size"]["name"] == "Cramér's V"
    lo, hi = out["effect_size"]["ci95"]
    assert lo < out["effect_size"]["value"] < hi


def test_a_2x2_with_a_small_expected_count_gets_fisher(ws):
    rows = [("t", "y")] * 1 + [("t", "n")] * 9 + [("c", "y")] * 7 + [("c", "n")] * 3
    df = pd.DataFrame(rows, columns=["arm", "out"])
    out = _call("compare_groups", file_path=_write(ws, "f.csv", df), outcome="out", group="arm")
    assert out["test"] == "Fisher's exact test"
    assert out["statistic"]["p"] == "0.020"          # 2490 / 125970 = 0.01977
    assert "fisher.test" in out["code_r"]


def test_a_large_2x2_gets_chi_square_with_yates(ws):
    rows = [("t", "y")] * 20 + [("t", "n")] * 30 + [("c", "y")] * 30 + [("c", "n")] * 20
    df = pd.DataFrame(rows, columns=["arm", "out"])
    out = _call("compare_groups", file_path=_write(ws, "y.csv", df), outcome="out", group="arm")
    chi2, _, _, _ = st.chi2_contingency(pd.crosstab(df.out, df.arm).to_numpy(), correction=True)
    assert "Yates" in out["test"] and out["statistic"]["X2"] == pytest.approx(chi2, rel=1e-3)


def test_missing_rows_are_dropped_and_counted(ws):
    df = pd.DataFrame({"group": ["A"] * 6 + ["B"] * 6 + ["A", ""],
                       "score": [1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, "", 9]})
    out = _call("compare_groups", file_path=_write(ws, "m.csv", df), outcome="score",
                group="group")
    assert out["n_used"] == 12 and out["n_dropped"] == 2


def test_a_group_under_five_is_refused(ws):
    said = _refused("compare_groups", file_path=_two(ws, [1, 2, 3, 4], [1, 2, 3, 4, 5, 6]),
                    outcome="score", group="group")
    assert "too small to test" in said


def test_a_column_that_does_not_exist_names_the_closest(ws):
    said = _refused("compare_groups", file_path=_two(ws, range(6), range(6)), outcome="scor",
                    group="group")
    assert "'scor' is not in the file" in said and "closest: score" in said


# ── correlate, regression, weighted_estimate ─────────────────────────────────────────────────


def test_correlate_matches_scipy_and_counts_outliers(ws):
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 60)
    y = x * 0.5 + rng.normal(0, 1, 60)
    x[0] = 9.0
    df = pd.DataFrame({"x": x.round(4), "y": y.round(4)})
    out = _call("correlate", file_path=_write(ws, "r.csv", df), x="x", y="y")
    r, _ = st.pearsonr(df.x, df.y)
    assert out["statistic"]["r"] == pytest.approx(r, rel=1e-3)
    lo, hi = out["effect_size"]["ci95"]
    assert lo < r < hi
    assert out["assumptions"][0]["result"] == "1"
    sp = _call("correlate", file_path="r.csv", x="x", y="y", method="spearman")
    assert sp["statistic"]["r"] == pytest.approx(st.spearmanr(df.x, df.y)[0], rel=1e-3)


def test_regression_matches_statsmodels(ws):
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(4)
    df = pd.DataFrame({"age": rng.integers(20, 70, 80), "group": rng.choice(["a", "b"], 80)})
    df["score"] = (2 + 0.1 * df.age + (df.group == "b") * 1.5 + rng.normal(0, 1, 80)).round(3)
    _write(ws, "reg.csv", df)
    out = _call("regression", file_path="reg.csv", formula="score ~ age + C(group)")
    ref = smf.ols("score ~ age + C(group)", data=df).fit()
    est = {r["term"]: r["estimate"] for r in out["coefficients"]}
    assert est["age"] == pytest.approx(ref.params["age"], rel=1e-3)
    assert out["r_squared"] == pytest.approx(ref.rsquared, rel=1e-3)
    assert "Breusch" in out["assumptions"][0]["check"] and set(out["vif"]) == {
        "C(group)[T.b]", "age"}
    assert "lm(score ~ age + factor(group)" in out["code_r"]


def test_logistic_regression_reports_odds_ratios_and_events_per_variable(ws):
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, 60)
    y = (rng.random(60) < 1 / (1 + np.exp(-x))).astype(int)
    _write(ws, "lg.csv", pd.DataFrame({"x": x.round(4), "y": y}))
    out = _call("regression", file_path="lg.csv", formula="y ~ x", family="binomial")
    row = next(r for r in out["coefficients"] if r["term"] == "x")
    assert row["exp_estimate"] == pytest.approx(math.exp(row["estimate"]), rel=1e-2)
    assert out["events_per_variable"] == min(y.sum(), 60 - y.sum())


@pytest.mark.parametrize("formula", [
    "y ~ __import__('os').system('x')",
    "y ~ x.__class__",
    "y ~ open('f')",
    "y ~ np.exp(x)",
    "y ~ x[0]",
    "y ~ lambda: 1",
    "y ~ I(__builtins__)",
])
def test_the_formula_whitelist_refuses_anything_but_columns_and_the_allowed_functions(
        ws, formula, monkeypatch):
    import patsy

    called = []
    monkeypatch.setattr(patsy, "dmatrices", lambda *a, **k: called.append(1))
    _write(ws, "w.csv", pd.DataFrame({"x": range(10), "y": range(10)}))
    _refused("regression", file_path="w.csv", formula=formula)
    assert not called


def test_the_formula_whitelist_allows_the_documented_forms():
    from packs.stats.stats import check_formula

    cols = ["y", "x", "my col", "g"]
    assert check_formula('np.log(y) ~ np.sqrt(x) + C(g) + I(x ** 2) + Q("my col")', cols) == \
        ["y", "x", "g", "my col"]


def test_weighted_estimate_kish_n_matches_a_hand_calculation(ws):
    w = [1, 1, 1, 2, 2, 3, 3, 4, 5, 6]          # Σw = 28, Σw² = 106 → 784 / 106
    df = pd.DataFrame({"w": w, "v": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    out = _call("weighted_estimate", file_path=_write(ws, "k.csv", df), variable="v", weight="w")
    assert out["kish_effective_n"] == pytest.approx(784 / 106, rel=1e-3)
    assert out["weighted_mean"] == pytest.approx(np.average(df.v, weights=w), rel=1e-3)
    assert "svydesign" in out["code_r"] and "consultant" in out["why"]


# ── power ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("d, n", [(0.5, 64), (0.8, 26), (0.2, 394)])
def test_sample_size_rounds_up_to_cohens_table(d, n):
    out = _call("sample_size", test="t_independent", effect_size=d)
    assert out["n"] == {"group_1": n, "group_2": n} and out["total_n"] == 2 * n
    assert "conventions, not recommendations" in out["convention"]


def test_the_other_power_families_and_the_inverse():
    assert _call("sample_size", test="two_proportions", p1=0.5, p2=0.3)["n"]["group_1"] == 93
    assert _call("sample_size", test="anova", effect_size=0.25, groups=3)["n"]["per_group"] == 53
    assert _call("sample_size", test="correlation", effect_size=0.3)["total_n"] == 85
    assert _call("sample_size", test="chi_square", effect_size=0.3, df=1)["total_n"] == 88
    assert _call("power_for_n", test="t_independent", effect_size=0.5, n=64)["power"] == \
        pytest.approx(0.80, abs=0.01)
    assert "groups" in _refused("sample_size", test="anova", effect_size=0.25)


# ── profile_dataset ──────────────────────────────────────────────────────────────────────────


def test_profile_withholds_an_email_column_by_header_and_by_values(ws):
    df = pd.DataFrame({"email": ["a@x.org", "b@y.org", "c@z.org"],
                       "contact": ["d@x.org", "e@y.org", "f@z.org"],
                       "age": [30, 40, 50]})
    out = _call("profile_dataset", file_path=_write(ws, "e.csv", df))
    assert out["identifier_columns"] == {"email": "email", "contact": "email"}
    text = repr(out)
    for v in df.email.tolist() + df.contact.tolist():
        assert v not in text
    assert next(c for c in out["columns"] if c["name"] == "age")["mean"] == 40


def test_profile_flags_problems_and_never_recodes(ws):
    (ws / "p.csv").write_text(
        "id,income,score,empty,band\n1,\"1,200\",-9,,a\n2,300,4,,b\n3,<5,5,,a\n"
        "4,250,6,,b\n4,250,6,,b\n", encoding="utf-8")
    out = _call("profile_dataset", file_path="p.csv")
    probs = "\n".join(out["problems"])
    assert "income: 2 number(s) stored as text" in probs
    assert "score: 1 value(s) of -9" in probs
    assert "empty: empty" in probs
    assert "1 duplicate row(s)" in probs
    assert "id: 1 duplicate value(s)" in probs
    assert next(c for c in out["columns"] if c["name"] == "band")["levels"] == {"a": 2, "b": 3}


def test_profile_refuses_a_file_over_the_size_limit(ws, monkeypatch):
    from config import get_config

    _write(ws, "big.csv", pd.DataFrame({"x": range(1000)}))
    monkeypatch.setitem(get_config()._data, "packs", {"max_file_mb": 0.001})
    assert "sample" in _refused("profile_dataset", file_path="big.csv")


# ── consult_prep ─────────────────────────────────────────────────────────────────────────────


def test_consult_prep_writes_not_given_for_empty_fields_and_undoes(ws):
    _write(ws, "data.csv", pd.DataFrame({"email": ["a@x.org"] * 3, "y": [1, 2, 3]}))
    snapshots.begin_turn("brief")
    out = _call("consult_prep", out_file="brief.md", question="Does tutoring raise scores?",
                data_file="data.csv")
    text = (ws / "brief.md").read_text(encoding="utf-8")
    assert "Does tutoring raise scores?" in text and text.count("_(not given)_") == 5
    assert "a@x.org" not in text and "`email` (email)" in text
    assert out["not_given"] == ["design", "outcome", "predictors", "tried", "constraints"]
    snapshots.undo_last()
    assert not (ws / "brief.md").exists()


def test_consult_prep_refuses_to_overwrite_the_data_file(ws):
    _write(ws, "data.csv", pd.DataFrame({"y": [1, 2, 3]}))
    assert "never overwrites" in _refused("consult_prep", out_file="data.csv", question="q",
                                          data_file="data.csv")
    assert (ws / "data.csv").read_text().startswith("y\n")


def test_profile_never_lists_a_name_hidden_in_a_level_or_free_text(ws):
    """No pattern finds a name in free text: a level shown is masked where it reads like one,
    and a column of sentences lists no levels at all."""
    df = pd.DataFrame({"clinician": ["Robert Smith", "Mary Ann Lee", "Robert Smith", "none"],
                       "notes": ["Robert Smith asked about results today"] * 2 + ["fine"] * 2})
    out = _call("profile_dataset", file_path=_write(ws, "n.csv", df))
    text = repr(out)
    assert "Robert" not in text and "Smith" not in text and "Mary" not in text
    notes = next(c for c in out["columns"] if c["name"] == "notes")
    assert notes["type"] == "text" and "levels" not in notes
