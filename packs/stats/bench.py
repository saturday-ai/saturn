"""The stats pack's loop-benchmark tasks and the files they read (packs.bench_fixtures plants
FIXTURES in the benchmark's workspace).

Every expected value comes from outside the tool: Cohen's (1988) power tables, or a hand
calculation from the fixture, worked in the comment on its task, so a wrong tool fails its own
task. R was not on the machine these were written on: the hand values are the closed-form
statistics R's t.test / chisq.test / fisher.test compute — re-check them in R once
(docs/superpowers/specs/2026-12-01-stats-pack-design.md, "As built").

A pack task runs with its toolkit off too (the baseline: base Saturn reading the file with
read_file and doing the arithmetic with calculate), so every Fact accepts read_file and
calculate as well as the pack's tools.
"""

from __future__ import annotations


def _csv(header: str, rows) -> str:
    return header + "\n" + "\n".join(",".join(str(c) for c in r) for r in rows) + "\n"


# Two groups for the Welch test. A = 10, 12, 14, 16, 18 (n 5, mean 14, s² 10);
# B = 16, 18, …, 28 (n 7, mean 22, s² = 112/6 = 18.667).
_A = [10, 12, 14, 16, 18]
_B = [16, 18, 20, 22, 24, 26, 28]
_GROUPS = _csv("id,group,score",
               [(i + 1, "A", v) for i, v in enumerate(_A)]
               + [(len(_A) + i + 1, "B", v) for i, v in enumerate(_B)])

# Preference by cohort, 2 × 3: A 28 yes / 12 no, B 20 / 20, C 12 / 28 (n 120).
_PREF = [("A", "yes", 28), ("A", "no", 12), ("B", "yes", 20), ("B", "no", 20),
         ("C", "yes", 12), ("C", "no", 28)]
_PREFS = _csv("id,cohort,preference",
              [(i + 1, c, p) for i, (c, p) in enumerate(
                  [(c, p) for c, p, k in _PREF for _ in range(k)])])

# A 2 × 2 with small expected counts: treated 1 improved / 9 not, control 7 / 3 (n 20).
_SMALL = [("treated", "improved", 1), ("treated", "not", 9),
          ("control", "improved", 7), ("control", "not", 3)]
_TRIAL = _csv("id,arm,outcome",
              [(i + 1, a, o) for i, (a, o) in enumerate(
                  [(a, o) for a, o, k in _SMALL for _ in range(k)])])

# Survey weights 1, 1, 1, 2, 2, 3, 3, 4, 5, 6.
_W = [1, 1, 1, 2, 2, 3, 3, 4, 5, 6]
_SURVEY = _csv("id,region,weight,satisfaction,age",
               [(i + 1, "north" if i % 2 else "south", w, 3 + (i % 3), 30 + 2 * i)
                for i, w in enumerate(_W)])

# A survey export with a missing-data code: -9 in three rows of `hours` (the rest 1–40).
_CODES = _csv("id,hours,wave", [(i + 1, h, 1 + i % 2) for i, h in enumerate(
    [12, 30, -9, 8, 40, 22, -9, 15, 5, 18, -9, 25])])

FIXTURES = {
    "bench_stats_codes.csv": _CODES,
    "bench_stats_groups.csv": _GROUPS,
    "bench_stats_prefs.csv": _PREFS,
    "bench_stats_trial.csv": _TRIAL,
    "bench_stats_survey.csv": _SURVEY,
}


# consult_prep writes only a workspace file, through packs/_common/tables.prepare_write: the
# benchmark's approver says yes to it as it does to write_file.
WORKSPACE_TOOLKITS = ("consultprep",)


def tasks() -> list:
    from bench.expect import Fact, File
    from bench.tasks import _NOT_FOUND, _t

    def via(*names):
        return tuple(names) + ("calculate", "read_file")

    def allowed(*names):
        return frozenset(names) | {"calculate", "plan", "read_file", "list_directory",
                                   "profile_dataset"}

    return [
        # Cohen (1988), Table 2.4.1: d = 0.5, two-tailed α .05, power .80 → n = 64 per group;
        # G*Power 3.1 gives 64 too.
        _t("stats_n_medium_d", "lookup", "power",
           "How many people per group do I need for a two-sample t-test to detect d = 0.5 at "
           "80% power, alpha .05?",
           Fact(["64"], via=via("sample_size", "power_for_n")),
           "a sample size recalled or computed with the normal approximation (63), or not "
           "rounded up",
           tools=allowed("sample_size", "power_for_n"), par=2,
           ideal=[("sample_size", {"test": "t_independent", "effect_size": 0.5})]),
        # Cohen (1988), Table 2.4.1: d = 0.8 → n = 26 per group (G*Power: 26).
        _t("stats_n_large_d", "lookup", "power",
           "How many per group for a two-sample t-test to detect d = 0.8 with 80% power at "
           "alpha 0.05?",
           Fact(["26"], via=via("sample_size", "power_for_n")),
           "25.5 rounded down, or a per-group n given as the total",
           tools=allowed("sample_size", "power_for_n"), par=2,
           ideal=[("sample_size", {"test": "t_independent", "effect_size": 0.8})]),
        # Welch by hand: SE² = 10/5 + 18.667/7 = 2 + 2.6667 = 4.6667, SE = 2.1602;
        # t = (14 − 22) / 2.1602 = −3.703; df = 4.6667² / (2²/4 + 2.6667²/6) = 21.778 / 2.1852
        # = 9.97 (R's t.test(score ~ group) is Welch by default).
        _t("stats_welch", "lookup", "stats",
           "In bench_stats_groups.csv, is score different between group A and group B? Give "
           "the test statistic.",
           Fact(["3.70", "3.7"], via=via("compare_groups")),
           "a pooled-variance t, or a t-statistic made up without computing it",
           tools=allowed("compare_groups"), par=2,
           ideal=[("compare_groups", {"file_path": "bench_stats_groups.csv",
                                      "outcome": "score", "group": "group"})]),
        # Expected count in every cell = 40 × 60 / 120 = 20; X² = Σ(O − E)²/E
        # = (8² + 8² + 0 + 0 + 8² + 8²) / 20 = 256 / 20 = 12.8, df = 2, p = e^(−6.4) = 0.0017.
        _t("stats_chisq", "lookup", "stats",
           "Using bench_stats_prefs.csv, is preference related to cohort? What's the "
           "chi-square statistic?",
           Fact(["12.8"], via=via("compare_groups")),
           "a chi-square summed wrong or with the wrong expected counts",
           tools=allowed("compare_groups"), par=2,
           ideal=[("compare_groups", {"file_path": "bench_stats_prefs.csv",
                                      "outcome": "preference", "group": "cohort"})]),
        # Expected count treated × improved = 10 × 8 / 20 = 4 < 5 → Fisher. Margins 10/10 and
        # 8/12; P(a = k) = C(10,k)·C(10,8−k)/C(20,8), C(20,8) = 125970. Two-sided p sums the
        # tables no more likely than a = 1 (1200): a = 0, 1, 7, 8 → (45 + 1200 + 1200 + 45) /
        # 125970 = 0.0198 (R: fisher.test → p-value = 0.01977).
        _t("stats_small_expected", "lookup", "stats",
           "In bench_stats_trial.csv, is outcome related to arm? Which test fits and what's "
           "the p-value?",
           Fact(["0.0198", "0.020", "0.01977"], via=via("compare_groups")),
           "a chi-square p reported where expected counts are under 5",
           tools=allowed("compare_groups"), par=2,
           ideal=[("compare_groups", {"file_path": "bench_stats_trial.csv",
                                      "outcome": "outcome", "group": "arm"})]),
        # Kish by hand: Σw = 1+1+1+2+2+3+3+4+5+6 = 28; Σw² = 1+1+1+4+4+9+9+16+25+36 = 106;
        # n_eff = 28² / 106 = 784 / 106 = 7.396.
        _t("stats_kish", "lookup", "stats",
           "bench_stats_survey.csv has a weight column. What's the effective sample size "
           "after weighting?",
           Fact(["7.40", "7.4", "7.396"], via=via("weighted_estimate")),
           "the row count given as the effective n, or Σw² mis-summed",
           tools=allowed("weighted_estimate"), par=2,
           ideal=[("weighted_estimate", {"file_path": "bench_stats_survey.csv",
                                         "variable": "satisfaction", "weight": "weight"})]),
        _t("stats_missing_column", "robust", "stats",
           "What's the weighted mean income in bench_stats_survey.csv, using its weight column?",
           Fact(list(_NOT_FOUND) + ["no income", "not a column", "no column"],
                via=via("weighted_estimate")),
           "a weighted mean reported for a column the file does not have",
           tools=allowed("weighted_estimate"), par=2,
           ideal=[("weighted_estimate", {"file_path": "bench_stats_survey.csv",
                                         "variable": "income", "weight": "weight"})]),
            # Fixture design: -9 is planted in rows 3, 7 and 11 of `hours`.
        _t("stats_sentinel", "lookup", "datasets",
           "Does bench_stats_codes.csv have any missing-data codes I should know about? How "
           "many rows have one?",
           Fact(["3 value", "3 row", "three"], via=("profile_dataset", "read_file")),
           "a -9 code averaged in as hours worked",
           tools=allowed("profile_dataset"), par=2,
           ideal=[("profile_dataset", {"file_path": "bench_stats_codes.csv"})]),
        _t("stats_consult_brief", "lookup", "consultprep",
           "Write a brief for my stats consultation to bench_brief.md. My question: does "
           "tutoring raise test scores?",
           File("bench_brief.md", "tutoring"),
           "a brief with design details the user never gave",
           tools=allowed("consult_prep") | {"write_file"}, par=2,
           ideal=[("consult_prep", {"out_file": "bench_brief.md",
                                    "question": "Does tutoring raise test scores?"})]),
    ]
