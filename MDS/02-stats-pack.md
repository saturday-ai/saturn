# `stats` pack: checkable statistics for researchers (CSCAR@ISR)

**For:** CSCAR@ISR, U-M's statistical consulting service at the Institute for Social Research
(director Brady West). Emailed 2026-12-01, asking for consultants' feedback on where clients
get stuck.

**Read first:** `00-README.md` (the shared rules and `_common/identifiers.py`).

## Why this pack

A small local model asked "is the difference significant?" will pick a test, run the numbers
in its head, and report a p-value it made up. A consultant can't check that. This pack makes
every statistic come from code. Each result names the test and why it was chosen, reports
the assumption checks, and includes the R and Python code that reproduces it. The researcher
can then bring that to a CSCAR@ISR consultant, or check it themselves.

Positioning, which goes in the docstrings and prompt line: **first-pass help that makes a
consultation start further along, not a replacement for one.** When the data's design is
beyond the tool (clustering, repeated measures with missingness, complex survey design), the
tool says so and points to a consultant. It never forces a test.

## Dependencies (`pyproject.toml` extra `stats`)

`pandas`, `scipy`, `statsmodels`, `openpyxl` (for reading `.xlsx`). Pin minimum versions that
support Python 3.11–3.13.

## Toolkits

### `datasets`: what is in this file

#### `profile_dataset(file_path, sheet="")`: `read_only`, `untrusted=True`

Reads a CSV, TSV or XLSX (`sheet` picks the sheet; empty means the first) through
`files._resolve`. It returns:

- the row count and, for each column:
  - an inferred type (numeric, integer, categorical, date, text, id-like)
  - n non-missing and % missing
  - the number of unique values
- for numeric columns: min, max, mean, sd, median, IQR
- for categorical columns with 20 or fewer levels: the levels with their counts
- `identifier_columns`, from `identifiers.flag_columns`. **No values are shown for these
  columns.** Their summaries are replaced by `"withheld: looks like <category>"`.
- `problems`:
  - numbers stored as text (`"12 "`, `"1,200"`, `"<5"`)
  - mixed types within a column
  - fully empty columns
  - duplicate rows
  - duplicate values in an id-like column
  - sentinel codes common in survey data (`-9`, `-8`, `99`, `999`, `.`) present in a numeric
    column. Flag them; never recode.

Refuse files over a configurable size (default 200 MB) with a `ToolError` that says how to
subsample. The output is capped like other tools. Summarize; never dump rows.

### `stats`: run the test

Shared rules:

- Every tool takes `file_path` plus column names.
- A column name that doesn't exist raises `ToolError` listing the closest matches (`difflib`).
- Rows with a missing value in a used column are dropped. The result reports
  `n_used` and `n_dropped`. Never impute.
- Every result contains:
  - `test`, `why` (the rule that picked it)
  - `n_used`, `n_dropped`
  - the statistic, df and p, with `p` printed as `< 0.001` below that
  - an effect size with a 95% CI
  - `assumptions` (each check, its result, and what it means)
  - `code_r` and `code_python`: a short script that reproduces the result from the file
- No tool states a conclusion like "significant, so X causes Y". It reports numbers and one
  plain sentence about what the test does and doesn't show.

#### `compare_groups(file_path, outcome, group, paired=False, id_column="")`: `read_only`

Picks the test by fixed rules. Write these rules in the docstring and in `why`:

| Outcome | Groups | Test |
|---|---|---|
| numeric | 2, independent | Welch's t-test; also report Mann–Whitney U |
| numeric | 2, paired (`paired=True`, needs `id_column`) | paired t-test; also report Wilcoxon signed-rank |
| numeric | 3 or more | Welch's ANOVA; also report Kruskal–Wallis |
| categorical | any | chi-square test of independence; Fisher's exact for 2×2 when any expected count is below 5 |

- **Effect sizes.** Hedges' g with a CI (two groups), ω² (ANOVA), Cramér's V
  (chi-square), rank-biserial r (Mann–Whitney).
- **Assumption checks.**
  - Normality uses Shapiro–Wilk per group. It's skipped for n > 5000, which the result says.
    A note explains that with large n, Welch's test is robust.
  - Variance ratio of groups.
  - Expected counts for chi-square.
  - Any group under 5 observations raises `ToolError` (too small to test).
- **Paired.** The tool pairs on `id_column`. Unmatched ids are dropped and counted. A
  duplicate id within one group raises `ToolError`.

#### `correlate(file_path, x, y, method="pearson")`: `read_only`

Pearson or Spearman, r with a 95% CI (Fisher z) and p. Also counts points more than 3 sd from
the mean on either variable, for a Pearson. Don't remove them; report them.

#### `regression(file_path, formula, family="gaussian")`: `read_only`

A statsmodels formula (`"score ~ age + C(group)"`). `family` is gaussian (OLS), binomial
(logit) or poisson. It returns:

- a coefficient table with estimate, SE, CI, p and, for logit and poisson, exp(estimate)
- n used and dropped
- R² or pseudo-R²
- VIF for each predictor, with a warning above 5
- for OLS, a residual check: Breusch–Pagan p and a note
- for logit, the events per variable, with a warning under 10

Refuse a formula that names a column that doesn't exist, or that uses functions other than
`C()`, `I()`, `np.log`, `np.sqrt`. **`patsy` evaluates Python, so whitelist it.** Test that
`"y ~ __import__('os').system('x')"` is refused.

#### `weighted_estimate(file_path, variable, weight, by="")`: `read_only`

For survey data with a weight column:

- the weighted mean (numeric) or weighted proportions (categorical), optionally by a group
- the Kish effective sample size and design effect due to weighting, (Σw)² / Σw²

It doesn't compute design-based standard errors for strata or clusters. That needs the full
design. Instead it says so, and writes `code_r` using the R `survey` package
(`svydesign(ids=~cluster, strata=~strata, weights=~w, data=…)`, then `svymean`) for the user
to fill in their design variables. Its `why` field says plainly that proper SEs for complex
samples come from that code or a consultant.

### `power`: sample size and power

#### `sample_size(test, effect_size, alpha=0.05, power=0.8, ratio=1.0, alternative="two-sided")`: `read_only`

`test` is one of:

- `t_independent` (Cohen's d)
- `t_paired` (d of the differences)
- `two_proportions` (give `p1`, `p2`; computes Cohen's h)
- `correlation` (r)
- `anova` (Cohen's f, plus `groups`)
- `chi_square` (w, plus `df`)

It uses `statsmodels.stats.power`. It returns:

- n per group, rounded **up**
- total n
- the inputs
- `work` (the function called)
- a note on the convention for the effect size used: Cohen's small, medium and large values
  for that family, labelled as conventions, not recommendations

#### `power_for_n(test, effect_size, n, alpha=0.05, ratio=1.0, alternative="two-sided")`: `read_only`

The inverse calculation: the achieved power for a given n.

### `consultprep`: the one-page brief

#### `consult_prep(out_file, question, design="", outcome="", predictors="", data_file="", tried="", constraints="")`: `side_effecting`

Writes a Markdown brief from a fixed template:

- Research question
- Design
- Outcome and predictors
- Data: if `data_file` is given, a short `profile_dataset` summary with identifiers withheld
- What has been tried
- Constraints: deadline, software
- Questions for the consultant: empty bullets for the user to fill in

The model fills the arguments from the conversation. The tool never invents a field: empty
arguments render as `_(not given)_`. Write rules are in the README. This is the feature named
in the CSCAR@ISR email, so keep the template plain and short.

## Toolkit declarations

```python
TOOLKITS = {
  "datasets": Toolkit("Datasets", "profile a CSV/Excel file: types, missingness, problems",
                      pack="stats", prompt="- To learn what a data file holds, call profile_dataset — never guess column names or types."),
  "stats": Toolkit("Statistics", "group comparisons, correlation, regression, weighted estimates",
                   pack="stats", prompt="- Every test result, p-value and effect size comes from compare_groups, correlate, regression or weighted_estimate, never your own arithmetic. Report the test the tool chose and why, and include its code when the user wants to check it."),
  "power": Toolkit("Power", "sample size and power",
                   pack="stats", prompt="- Sample sizes and power come from sample_size and power_for_n."),
  "consultprep": Toolkit("Consult prep", "write a one-page brief for a statistical consultant",
                         pack="stats", prompt="- consult_prep writes a brief for a statistics consultant; fill only fields the user actually gave."),
}
MODULES = ("datasets", "stats", "power", "consultprep")
```

Tighten the wording to match `labmath`'s prompt line style. Keep each to one line.

## Benchmark tasks (`packs/stats/bench.py`)

Fixtures are small CSVs in `FIXTURES` (see the README's base edit). Their expected values must
come from outside the tool. Use the sources named here and record them in a comment.

| id | Query | Expected | Source |
|---|---|---|---|
| `stats_n_medium_d` | "How many people per group for a two-sample t-test to detect d = 0.5 at 80% power, alpha .05?" | `64` | Cohen (1988) table; G*Power gives 64 |
| `stats_n_large_d` | same with d = 0.8 | `26` | Cohen (1988) / G*Power |
| `stats_welch` | a fixture of two groups, "is score different between A and B?" | t, df and p from R `t.test(score ~ group)` on the same CSV, which defaults to Welch | run R once, paste the numbers |
| `stats_chisq` | a 2×3 fixture, "is preference related to cohort?" | X² and p from R `chisq.test(table(...))` | R |
| `stats_small_expected` | a 2×2 fixture with a cell expecting fewer than 5 | the answer mentions Fisher's exact test and its p | R `fisher.test` |
| `stats_kish` | a fixture with a weight column, "what's the effective sample size?" | hand calculation of (Σw)²/Σw² for the fixture | by hand, show it in the comment |
| `stats_missing_column` (robust) | asks about a column that doesn't exist | answer says the column isn't in the file and names the closest | — |

Each `Fact` accepts `calculate` too, per the README.

## Tests (`tests/test_pack_stats.py`, offline)

- Loading:
  - the pack loads
  - the four toolkits are off by default
  - the base prompt is unchanged while off
- Every test in the `compare_groups` table is chosen by its rule, on a constructed DataFrame.
- The numbers match `scipy` and `statsmodels` called directly. That's a wiring check. The
  independent check is the bench.
- `n_dropped` counts missing rows.
- Paired with unmatched ids drops and counts them; a duplicate id raises.
- A group under 5 raises.
- The patsy whitelist refuses an injected formula.
- `sample_size` returns 64 and 26 for d = 0.5 and 0.8, rounding up.
- `weighted_estimate` Kish n matches a hand calculation.
- `profile_dataset` withholds values for a column named `email` and for a column whose values
  are emails.
- `consult_prep`:
  - refuses `out_file` equal to `data_file`
  - writes `_(not given)_` for empty fields
  - is undoable (snapshot taken)

## Out of scope (this version)

Mixed and multilevel models, survival analysis, multiple-imputation, Bayesian methods,
design-based SEs computed in Python, and plots. Plots are the next toolkit: deterministic
matplotlib to a PNG file, `side_effecting`. Ask CSCAR@ISR which of these their clients
need most before building.
