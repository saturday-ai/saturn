"""
The stats pack — checkable statistics for researchers (written for CSCAR@ISR's clients).

First-pass help that makes a consultation start further along, not a replacement for one.
A small local model asked "is the difference significant?" picks a test, runs the numbers in
its head and reports a p-value it made up. Here every statistic comes from code (scipy,
statsmodels), names the test and the rule that picked it, reports its assumption checks, and
carries R and Python code that reproduces it. When a design is beyond the tools (clustering,
repeated measures with missingness, a complex survey design) they say so and point to a
consultant; they never force a test.

Toolkits:
  datasets     profile_dataset — what a CSV / Excel file holds, identifiers withheld
  stats        compare_groups, correlate, regression, weighted_estimate
  power        sample_size, power_for_n
  consultprep  consult_prep — a one-page brief for a statistical consultant

Turn one on with `/tools on stats` (each key the same way). Install the dependencies with
`pip install 'saturn-agent[stats]'`.
"""

from tools.toolspec import Toolkit

TOOLKITS = {
    "datasets": Toolkit(
        "Datasets", "profile a CSV/Excel file: types, missingness, problems",
        pack="stats",
        prompt=("- What a data file holds — its columns, types, missing values and problems — "
                "comes from profile_dataset; never guess a column's name or type."),
    ),
    "stats": Toolkit(
        "Statistics", "group comparisons, correlation, regression, weighted estimates",
        pack="stats",
        prompt=("- Every test, p-value and effect size comes from compare_groups, correlate, "
                "regression or weighted_estimate, never from your own arithmetic; say which "
                "test the tool chose and why, and give its code when the user wants to check "
                "it."),
    ),
    "power": Toolkit(
        "Power", "sample size and power",
        pack="stats",
        prompt=("- Sample sizes and power come from sample_size and power_for_n, never from "
                "your own arithmetic."),
    ),
    "consultprep": Toolkit(
        "Consult prep", "write a one-page brief for a statistical consultant",
        pack="stats",
        prompt=("- consult_prep writes a brief for a statistics consultant; fill only the "
                "fields the user actually gave."),
    ),
}

MODULES = ("datasets", "stats", "power", "consultprep")
