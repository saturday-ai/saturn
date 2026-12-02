# `stats` pack — checkable statistics for researchers (2026-12-01)

For CSCAR@ISR (U-M's statistical consulting service at ISR) and the researchers it serves.
Built from `MDS/02-stats-pack.md` on the pack seam (`docs/superpowers/specs/2026-10-29-packs-design.md`).

## Why

A small local model asked "is the difference significant?" picks a test, runs the numbers in
its head and reports a p-value it made up. Here every statistic comes from code, names the
test and the rule that picked it, reports its assumption checks, and carries R and Python code
that reproduces it. First-pass help that makes a consultation start further along, not a
replacement for one: when a design is beyond the tools (clustering, repeated measures with
missingness, a complex sample) they say so and point to a consultant.

## Toolkits (all off until `/tools on <key>`; `pip install 'saturn-agent[stats]'`)

| Toolkit | Tools | Risk |
|---|---|---|
| `datasets` | `profile_dataset` | read_only, untrusted |
| `stats` | `compare_groups`, `correlate`, `regression`, `weighted_estimate` | read_only |
| `power` | `sample_size`, `power_for_n` | read_only |
| `consultprep` | `consult_prep` | side_effecting |

- **`profile_dataset(file_path, sheet)`** — rows; per column type (numeric, integer,
  categorical, date, text, id-like), n, % missing, unique; numeric summaries; levels (≤ 20)
  with counts. Problems: numbers stored as text, mixed types, empty columns, duplicate rows,
  duplicate ids, missing-data codes (-9, -8, 99/999 when they stand apart, '.') — flagged,
  never recoded. Identifier columns withheld ("withheld: looks like <category>"). Size limit
  `packs.max_file_mb` (200).
- **`compare_groups(file_path, outcome, group, paired, id_column)`** — the rule table:
  numeric × 2 independent → Welch t (+ Mann–Whitney U, rank-biserial r); numeric × 2 paired →
  paired t (+ Wilcoxon); numeric × 3+ → Welch ANOVA (+ Kruskal–Wallis); categorical → χ² of
  independence (Yates on a 2×2, as R), Fisher's exact on a 2×2 with any expected count < 5.
  Effect sizes with 95% CIs: Hedges' g / g_z, ω² (CI from the classic F's noncentrality),
  Cramér's V (CI by noncentral χ² inversion), Fisher's conditional-MLE odds ratio. Checks:
  Shapiro–Wilk per group (skipped over n = 5000, said), variance ratio, expected counts. A
  group under 5 refused; paired drops and counts unmatched ids, refuses a repeated id.
- **`correlate`** — Pearson / Spearman, r with a Fisher-z CI, points beyond 3 sd counted.
- **`regression(file_path, formula, family)`** — OLS / logit / Poisson; coefficients with
  SE, CI, p and exp(estimate); VIF (warn > 5); Breusch–Pagan for OLS; events per variable for
  logit (warn < 10). The formula is checked token by token before patsy sees it: column names,
  numbers, operators, `C()`, `I()`, `Q("name")`, `np.log`, `np.sqrt` only.
- **`weighted_estimate(file_path, variable, weight, by)`** — weighted mean or proportions,
  Kish n_eff = (Σw)²/Σw², design effect; `code_r` with `survey::svydesign` for the user's
  design variables. No design-based SEs in Python.
- **`sample_size` / `power_for_n`** — statsmodels.stats.power (Fisher-z formula for a
  correlation), rounded up, Cohen's conventions labelled as conventions.
- **`consult_prep(out_file, question, …)`** — the one-page brief; empty fields are
  `_(not given)_`; never overwrites `data_file`.

Every result: `test`, `why`, `n_used`, `n_dropped`, statistic / df / p (`< 0.001`), effect
size with CI where the test has one, `assumptions`, `code_r`, `code_python`, and one plain
sentence of what the test does and does not show.

## As built

- Table reading, the write path and the profiler live in `packs/_common/` (`tables.py`,
  `profile.py`), shared with the clinical and survey packs, so no pack needs another installed.
- Design matrices are built with `patsy.dmatrices` directly in an environment holding only
  `np`, after `check_formula`; statsmodels then fits the arrays. This avoids depending on which
  formula engine statsmodels picks.
- The profile shows a date column by year only, and masks any shown text that a pattern flags
  or that reads like a name (two to four capitalised words); a column whose levels read like
  sentences lists no levels. Both came from the clinical pack's no-echo test.
- `weighted_estimate` has no effect size: it is an estimate, not a test.
- The Wilcoxon statistic is scipy's W (the smaller rank sum); the result says R's V differs.
- Bench: R was not on the build machine. The expected values are closed-form hand
  calculations (Welch t = −3.703, df 9.97; χ² = 12.8; Fisher p = 2490/125970 = 0.0198;
  Kish n = 784/106) and Cohen's table (64, 26). Re-check the first three in R once.
- Two bench tasks beyond the spec's table — `stats_sentinel` (datasets) and
  `stats_consult_brief` (consultprep) — because the suite's coverage check requires a task for
  every toolkit.

## Measured

_Pending: `python benchmark.py --loop --toolkit datasets,stats,power,consultprep` with and
without `--on`, qwen3.5:4b, 3 runs a side._

## Next

Plots (deterministic matplotlib to a PNG, side_effecting), then mixed models — ask CSCAR@ISR
which their clients need most.
