"""
Statistics — the test, computed, with its reasons, its checks and the code that reproduces it.

  compare_groups     picks the test by fixed rules (the table in its docstring)
  correlate          Pearson or Spearman, r with a Fisher-z 95% CI
  regression         OLS, logit or Poisson from a formula (a whitelisted one — patsy evaluates
                     Python, so a formula is checked token by token before it is evaluated)
  weighted_estimate  weighted mean / proportions, Kish effective n; design-based SEs are
                     left to the R `survey` code it writes, or a consultant

Shared rules: a column that does not exist is refused with the closest names; a row missing a
value in a used column is dropped and counted (`n_used`, `n_dropped`), never imputed. Every
result names the `test` and `why`, its statistic, df and p (`< 0.001` below that), an effect
size with a 95% CI where the test has one, its `assumptions`, and `code_r` / `code_python`
that reproduce it from the file. No result states a conclusion beyond what the test shows:
first-pass help that makes a consultation start further along, not a replacement for one.
"""

from __future__ import annotations

import io
import keyword
import math
import re
import tokenize

import numpy as np
import pandas as pd
from scipy import optimize, stats as st

from packs._common import tables
from packs._common.profile import num, safe
from tools.toolspec import ToolError, register_tool

MIN_GROUP = 5
SHAPIRO_MAX = 5000
CONSULT = ("If the design has clustering, repeated measures with missing data or a complex "
           "sample, this test does not account for it: take it to a statistical consultant "
           "(at U-M, CSCAR).")


# ── shared pieces ────────────────────────────────────────────────────────────────────────────

def _p(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _r_col(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z.][A-Za-z0-9._]*", name) else f"`{name}`"


def _r_read(path_shown: str) -> str:
    if path_shown.lower().endswith((".xlsx", ".xlsm")):
        return f'library(readxl)\nd <- read_excel("{path_shown}")'
    if path_shown.lower().endswith((".tsv", ".tab")):
        return f'd <- read.delim("{path_shown}")'
    return f'd <- read.csv("{path_shown}", check.names = FALSE)'


def _py_read(path_shown: str) -> str:
    if path_shown.lower().endswith((".xlsx", ".xlsm")):
        return f'd = pd.read_excel("{path_shown}")'
    sep = ', sep="\\t"' if path_shown.lower().endswith((".tsv", ".tab")) else ""
    return f'd = pd.read_csv("{path_shown}"{sep})'


def _load(file_path: str, *names: str) -> "tuple[pd.DataFrame, str, list[str]]":
    df, path = tables.read_table(file_path)
    cols = [tables.column(df, n) for n in names if str(n or "").strip()]
    return df, tables.shown_path(path), cols


def _numeric_or_refuse(df: pd.DataFrame, col: str) -> pd.Series:
    """The column as numbers. A column where fewer than half the present values are numbers is
    not numeric: refused, naming what it holds."""
    vals = tables.numeric(df[col])
    present = ~tables.is_missing(df[col])
    if present.sum() and vals[present].notna().mean() < 0.5:
        ex = ", ".join(repr(safe(v)) for v in df.loc[present & vals.isna(), col].unique()[:3])
        raise ToolError(f"{col} is not numeric (e.g. {ex}); use a numeric column, or fix the "
                        "values (profile_dataset lists the problems)")
    return vals


def _hedges_g(a: np.ndarray, b: np.ndarray) -> dict:
    n1, n2 = len(a), len(b)
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else float("nan")
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    g = j * d
    se = math.sqrt((n1 + n2) / (n1 * n2) + g * g / (2 * (n1 + n2)))
    return {"name": "Hedges' g", "value": num(g), "ci95": [num(g - 1.96 * se), num(g + 1.96 * se)],
            "work": f"d = (mean1 − mean2) / pooled sd = {num(d)}; g = d × (1 − 3/(4(n1+n2)−9)) "
                    f"= {num(g)}; SE = √((n1+n2)/(n1·n2) + g²/(2(n1+n2))) = {num(se)}"}


def _shapiro(groups: "dict[str, np.ndarray]") -> "list[dict]":
    out = []
    for name, vals in groups.items():
        if len(vals) > SHAPIRO_MAX:
            out.append({"check": f"normality of {name} (Shapiro–Wilk)", "result": "skipped",
                        "meaning": f"n = {len(vals)} is over {SHAPIRO_MAX}; with samples this "
                                   "large the t-test is robust to non-normality"})
            continue
        w, p = st.shapiro(vals)
        out.append({"check": f"normality of {name} (Shapiro–Wilk)",
                    "result": f"W = {num(w)}, p = {_p(p)}",
                    "meaning": ("departs from normal; the rank-based test beside it does not "
                                "assume normality" if p < 0.05 else "no evidence against normal")})
    return out


def _variance_ratio(groups: "dict[str, np.ndarray]") -> dict:
    v = {k: float(np.var(x, ddof=1)) for k, x in groups.items()}
    lo, hi = min(v.values()), max(v.values())
    ratio = hi / lo if lo > 0 else float("inf")
    return {"check": "variance ratio (largest / smallest group variance)",
            "result": f"{num(ratio)}",
            "meaning": ("unequal spreads — Welch's test does not assume equal variances"
                        if ratio > 2 else "similar spreads")}


def _ncx2_ci(chi2: float, df: int, n: int, k: int) -> list:
    """95% CI for Cramér's V by inverting the noncentral chi-square (Smithson 2003):
    V = √(λ / (n(k−1))) at the λ that puts the observed χ² at the 97.5th / 2.5th percentile."""
    def bound(q):
        f = lambda lam: st.ncx2.cdf(chi2, df, lam) - q if lam > 0 else st.chi2.cdf(chi2, df) - q
        if f(0.0) < 0:
            return 0.0
        hi = max(10.0, chi2 * 4)
        while f(hi) > 0:
            hi *= 2
        return optimize.brentq(f, 0.0, hi)
    lo, up = bound(0.975), bound(0.025)
    return [num(math.sqrt(lo / (n * (k - 1)))), num(math.sqrt(up / (n * (k - 1))))]


# ── compare_groups ───────────────────────────────────────────────────────────────────────────

_RULES = ("numeric outcome, 2 independent groups → Welch's t-test (Mann–Whitney U beside it); "
          "numeric, 2 groups paired → paired t-test (Wilcoxon signed-rank beside it); "
          "numeric, 3+ groups → Welch's ANOVA (Kruskal–Wallis beside it); "
          "categorical outcome → chi-square test of independence, or Fisher's exact test for a "
          "2×2 table with any expected count below 5")


@register_tool("read_only")
def compare_groups(file_path: str, outcome: str, group: str, paired: bool = False,
                   id_column: str = "") -> dict:
    """Compares an outcome across groups, picking the test by fixed rules:
    numeric outcome, 2 independent groups -> Welch's t-test (also Mann-Whitney U);
    numeric, 2 groups, paired=True with id_column -> paired t-test (also Wilcoxon signed-rank);
    numeric, 3+ groups -> Welch's ANOVA (also Kruskal-Wallis);
    categorical outcome (text, or only 2 distinct values) -> chi-square test of independence,
    or Fisher's exact test for a 2x2 table with any expected count below 5.
    Returns the test and why, n used and dropped (rows missing a value), the statistic, df and
    p, an effect size with a 95% CI (Hedges' g, omega squared, Cramer's V), the assumption
    checks, and R and Python code that reproduce it. A group under 5 observations is refused."""
    df, shown, (y, g, *rest) = _load(file_path, outcome, group, id_column if paired else "")
    pid = rest[0] if rest else None
    if paired and not pid:
        raise ToolError("paired=True needs id_column: the column that says which rows belong "
                        "to the same subject")
    used = [y, g] + ([pid] if pid else [])
    keep = ~pd.concat([tables.is_missing(df[c]) for c in used], axis=1).any(axis=1)
    n_total = len(df)
    d = df[keep].copy()
    d[g] = d[g].astype(str).str.strip()
    raw_y = d[y].astype(str).str.strip()
    as_num = tables.numeric(d[y])
    numeric_outcome = as_num.notna().mean() >= 0.95 and as_num.nunique() > 2
    if numeric_outcome:
        not_num = int(as_num.isna().sum())
        d = d[as_num.notna()]
        d[y] = as_num[as_num.notna()]
    else:
        not_num = 0
        d[y] = raw_y
    n_dropped = n_total - len(d)
    levels = sorted(d[g].unique(), key=str)
    if len(levels) < 2:
        raise ToolError(f"{g} has {len(levels)} group(s) among the rows with values: a "
                        "comparison needs at least two")
    sizes = d[g].value_counts()
    small = {k: int(v) for k, v in sizes.items() if v < MIN_GROUP}
    if small:
        raise ToolError(f"too small to test: group(s) {small} have fewer than {MIN_GROUP} "
                        "observations. Combine groups or collect more data; a test on so few "
                        "is not meaningful.")
    base = {"file": shown, "outcome": y, "group": g, "n_used": int(len(d)),
            "n_dropped": int(n_dropped), "groups": {k: int(sizes[k]) for k in levels},
            "rules": _RULES}
    if not_num:
        base["dropped_note"] = f"{not_num} row(s) had an outcome that is not a number"
    rq, pq = _r_read(shown), _py_read(shown)
    ry, rg = _r_col(y), _r_col(g)

    if not numeric_outcome:
        return {**base, **_categorical(d, y, g, rq, pq, ry, rg)}
    groups = {k: d.loc[d[g] == k, y].to_numpy(float) for k in levels}
    if paired:
        if len(levels) != 2:
            raise ToolError(f"paired needs exactly 2 groups (conditions); {g} has {len(levels)}: "
                            f"{', '.join(map(safe, levels[:6]))}")
        return {**base, **_paired(d, y, g, pid, levels, rq, pq, ry, rg)}
    if len(levels) == 2:
        return {**base, **_two_groups(groups, levels, y, g, rq, pq, ry, rg)}
    return {**base, **_anova(groups, d, y, g, rq, pq, ry, rg)}


def _two_groups(groups, levels, y, g, rq, pq, ry, rg) -> dict:
    a, b = groups[levels[0]], groups[levels[1]]
    t, p = st.ttest_ind(a, b, equal_var=False)
    v1, v2 = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df_w = (v1 + v2) ** 2 / (v1 ** 2 / (len(a) - 1) + v2 ** 2 / (len(b) - 1))
    u, pu = st.mannwhitneyu(a, b, alternative="two-sided")
    rb = 2 * u / (len(a) * len(b)) - 1
    return {
        "test": "Welch's two-sample t-test",
        "why": "numeric outcome and 2 independent groups; Welch's test does not assume equal "
               "variances (the default in R's t.test)",
        "statistic": {"t": num(t), "df": num(df_w), "p": _p(p)},
        "means": {k: num(groups[k].mean()) for k in levels},
        "sds": {k: num(groups[k].std(ddof=1)) for k in levels},
        "mean_difference": num(a.mean() - b.mean()),
        "effect_size": _hedges_g(a, b),
        "also": {"test": "Mann–Whitney U (rank-based)", "U": num(u), "p": _p(pu),
                 "rank_biserial_r": num(rb)},
        "assumptions": _shapiro(groups) + [_variance_ratio(groups)],
        "reading": (f"The test asks whether mean {y} differs between {levels[0]} and "
                    f"{levels[1]}. A small p says a difference this large would be unusual if "
                    "the means were equal; it does not say why they differ. " + CONSULT),
        "code_r": f"{rq}\nt.test({ry} ~ {rg}, data = d)\nwilcox.test({ry} ~ {rg}, data = d)",
        "code_python": (f"import pandas as pd\nfrom scipy import stats\n{pq}\n"
                        f"a = d.loc[d[{g!r}].astype(str) == {levels[0]!r}, {y!r}].dropna()\n"
                        f"b = d.loc[d[{g!r}].astype(str) == {levels[1]!r}, {y!r}].dropna()\n"
                        "print(stats.ttest_ind(a, b, equal_var=False))\n"
                        "print(stats.mannwhitneyu(a, b, alternative='two-sided'))"),
    }


def _paired(d, y, g, pid, levels, rq, pq, ry, rg) -> dict:
    dup = d.duplicated(subset=[pid, g], keep=False)
    if dup.any():
        ids = list(dict.fromkeys(d.loc[dup, pid].astype(str)))[:5]
        raise ToolError(f"{pid} repeats within a group ({len(ids)} id(s), e.g. "
                        f"{', '.join(map(safe, ids))}): a paired test needs one row per id per "
                        "group. Average or pick the repeated rows first.")
    wide = d.pivot(index=pid, columns=g, values=y)
    matched = wide.dropna()
    unmatched = int(len(wide) - len(matched))
    if len(matched) < MIN_GROUP:
        raise ToolError(f"only {len(matched)} id(s) have both {levels[0]} and {levels[1]}: "
                        f"too small to test (fewer than {MIN_GROUP})")
    a, b = matched[levels[0]].to_numpy(float), matched[levels[1]].to_numpy(float)
    diff = a - b
    t, p = st.ttest_rel(a, b)
    w, pw = st.wilcoxon(a, b)
    n = len(diff)
    dz = diff.mean() / diff.std(ddof=1)
    j = 1 - 3 / (4 * (n - 1) - 1)
    gz = j * dz
    se = math.sqrt(1 / n + gz * gz / (2 * n))
    return {
        "test": "paired t-test",
        "why": f"numeric outcome measured twice on the same {pid}s (paired=True)",
        "pairs": n, "unmatched_ids_dropped": unmatched,
        "statistic": {"t": num(t), "df": n - 1, "p": _p(p)},
        "mean_difference": num(diff.mean()),
        "effect_size": {"name": "Hedges' g_z (paired)", "value": num(gz),
                        "ci95": [num(gz - 1.96 * se), num(gz + 1.96 * se)],
                        "work": f"d_z = mean(diff) / sd(diff) = {num(dz)}; g_z = d_z × "
                                f"(1 − 3/(4(n−1)−1)) = {num(gz)}"},
        "also": {"test": "Wilcoxon signed-rank", "W": num(w), "p": _p(pw),
                 "note": "W is the smaller signed-rank sum (scipy); R reports V, the positive one"},
        "assumptions": _shapiro({"the differences": diff}),
        "reading": ("The test asks whether the mean within-subject difference is zero. "
                    + CONSULT),
        "code_r": (f"{rq}\nw <- reshape(d[, c(\"{pid}\", \"{g}\", \"{y}\")], idvar = \"{pid}\", "
                   f"timevar = \"{g}\", direction = \"wide\")\nw <- na.omit(w)\n"
                   f"t.test(w[[\"{y}.{levels[0]}\"]], w[[\"{y}.{levels[1]}\"]], paired = TRUE)"),
        "code_python": (f"import pandas as pd\nfrom scipy import stats\n{pq}\n"
                        f"w = d.pivot(index={pid!r}, columns={g!r}, values={y!r}).dropna()\n"
                        f"print(stats.ttest_rel(w[{levels[0]!r}], w[{levels[1]!r}]))\n"
                        f"print(stats.wilcoxon(w[{levels[0]!r}], w[{levels[1]!r}]))"),
    }


def _anova(groups, d, y, g, rq, pq, ry, rg) -> dict:
    from statsmodels.stats.oneway import anova_oneway, confint_effectsize_oneway

    k, n = len(groups), sum(len(x) for x in groups.values())
    welch = anova_oneway([groups[x] for x in groups], use_var="unequal")
    h, pk = st.kruskal(*groups.values())
    grand = np.concatenate(list(groups.values())).mean()
    ssb = sum(len(x) * (x.mean() - grand) ** 2 for x in groups.values())
    ssw = sum(((x - x.mean()) ** 2).sum() for x in groups.values())
    msw = ssw / (n - k)
    omega = (ssb - (k - 1) * msw) / (ssb + ssw + msw)
    f_classic = (ssb / (k - 1)) / msw
    ci = confint_effectsize_oneway(f_classic, (k - 1, n - k), nobs=n)
    lo, hi = (max(0.0, float(v)) for v in ci.ci_omega2)
    df1, df2 = welch.df
    return {
        "test": "Welch's one-way ANOVA",
        "why": f"numeric outcome and {k} groups; Welch's ANOVA does not assume equal variances",
        "statistic": {"F": num(welch.statistic), "df": [num(df1), num(df2)],
                      "p": _p(welch.pvalue)},
        "means": {x: num(v.mean()) for x, v in groups.items()},
        "effect_size": {"name": "omega squared (ω²)", "value": num(max(omega, 0.0)),
                        "ci95": [num(lo), num(hi)],
                        "work": f"ω² = (SSB − (k−1)·MSW) / (SST + MSW) = ({num(ssb)} − "
                                f"{k - 1}·{num(msw)}) / ({num(ssb + ssw)} + {num(msw)}); CI from "
                                "the classic F's noncentrality"},
        "also": {"test": "Kruskal–Wallis (rank-based)", "H": num(h), "df": k - 1, "p": _p(pk)},
        "assumptions": _shapiro(groups) + [_variance_ratio(groups)],
        "reading": ("The test asks whether all group means are equal; a small p says at least "
                    "one differs, not which. Pairwise comparisons need a correction for "
                    "multiple tests. " + CONSULT),
        "code_r": (f"{rq}\noneway.test({ry} ~ {rg}, data = d, var.equal = FALSE)\n"
                   f"kruskal.test({ry} ~ {rg}, data = d)"),
        "code_python": (f"import pandas as pd\nfrom scipy import stats\n"
                        "from statsmodels.stats.oneway import anova_oneway\n"
                        f"{pq}\nd = d.dropna(subset=[{y!r}, {g!r}])\n"
                        f"groups = [x[{y!r}] for _, x in d.groupby({g!r})]\n"
                        "print(anova_oneway(groups, use_var='unequal'))\n"
                        "print(stats.kruskal(*groups))"),
    }


def _categorical(d, y, g, rq, pq, ry, rg) -> dict:
    table = pd.crosstab(d[y], d[g])
    obs = table.to_numpy()
    n = int(obs.sum())
    chi2_u, p_u, dof, expected = st.chi2_contingency(obs, correction=False)
    k = min(obs.shape)
    v = math.sqrt(chi2_u / (n * (k - 1))) if k > 1 else float("nan")
    low = int((expected < 5).sum())
    counts = {safe(r): {safe(c): int(table.loc[r, c]) for c in table.columns} for r in table.index}
    expected_check = {"check": "expected counts", "result": f"min {num(expected.min())}; "
                      f"{low} of {expected.size} cell(s) below 5",
                      "meaning": ("the chi-square approximation is fine" if not low else
                                  "some expected counts are small; the chi-square p is less "
                                  "reliable")}
    effect = {"name": "Cramér's V", "value": num(v), "ci95": _ncx2_ci(chi2_u, dof, n, k),
              "work": f"V = √(χ² / (n·(min(r,c)−1))) = √({num(chi2_u)} / ({n}·{k - 1}))"}
    common = {"table": counts, "effect_size": effect, "assumptions": [expected_check],
              "code_python": (f"import pandas as pd\nfrom scipy import stats\n{pq}\n"
                              f"t = pd.crosstab(d[{y!r}], d[{g!r}])\n")}
    if obs.shape == (2, 2) and low:
        from scipy.stats.contingency import odds_ratio

        _or, p = st.fisher_exact(obs)
        cond = odds_ratio(obs, kind="conditional")
        ci = cond.confidence_interval(0.95)
        chi2_y, p_y, _, _ = st.chi2_contingency(obs, correction=True)
        common["code_python"] += "print(stats.fisher_exact(t))"
        return {
            "test": "Fisher's exact test",
            "why": f"a 2×2 table with {low} expected count(s) below 5, where the chi-square "
                   "approximation is unreliable",
            "statistic": {"odds_ratio": num(cond.statistic), "p": _p(p)},
            "odds_ratio_ci95": [num(ci.low), num(ci.high)],
            "also": {"test": "chi-square with Yates' correction (unreliable here)",
                     "X2": num(chi2_y), "df": 1, "p": _p(p_y)},
            "reading": (f"The test asks whether {y} is related to {g}. The odds ratio is the "
                        "conditional maximum-likelihood estimate (as R's fisher.test). "
                        + CONSULT),
            "code_r": f"{rq}\nfisher.test(table(d${ry}, d${rg}))",
            **common,
        }
    yates = obs.shape == (2, 2)
    chi2, p, _, _ = st.chi2_contingency(obs, correction=yates)
    common["code_python"] += f"print(stats.chi2_contingency(t, correction={yates}))"
    return {
        "test": "chi-square test of independence" + (" (Yates' continuity correction)"
                                                     if yates else ""),
        "why": "categorical outcome" + ("; a 2×2 table gets Yates' correction, as R's "
                                        "chisq.test does by default" if yates else ""),
        "statistic": {"X2": num(chi2), "df": int(dof), "p": _p(p)},
        "reading": (f"The test asks whether {y} is related to {g}; it says nothing about "
                    "direction or cause. " + CONSULT),
        "code_r": f"{rq}\nchisq.test(table(d${ry}, d${rg}))",
        **common,
    }


# ── correlate ────────────────────────────────────────────────────────────────────────────────

@register_tool("read_only")
def correlate(file_path: str, x: str, y: str, method: str = "pearson") -> dict:
    """Correlation between two numeric columns: method "pearson" or "spearman". Returns r with
    a 95% CI (Fisher z), p, n used and dropped (rows missing either value), and, for Pearson,
    the points more than 3 sd from the mean on either variable (counted, never removed), with
    R and Python code that reproduce it."""
    method = str(method or "pearson").strip().lower()
    if method not in ("pearson", "spearman"):
        raise ToolError(f"method must be 'pearson' or 'spearman', not {method!r}")
    df, shown, (cx, cy) = _load(file_path, x, y)
    vx, vy = _numeric_or_refuse(df, cx), _numeric_or_refuse(df, cy)
    keep = vx.notna() & vy.notna()
    a, b = vx[keep].to_numpy(float), vy[keep].to_numpy(float)
    n = len(a)
    if n < 4:
        raise ToolError(f"only {n} row(s) have both {cx} and {cy}: too few for a correlation")
    r, p = (st.pearsonr(a, b) if method == "pearson" else st.spearmanr(a, b))
    r, p = float(r), float(p)
    z, se = math.atanh(max(min(r, 0.999999), -0.999999)), 1 / math.sqrt(n - 3)
    ci = [num(math.tanh(z - 1.96 * se)), num(math.tanh(z + 1.96 * se))]
    out = {
        "file": shown, "x": cx, "y": cy,
        "test": f"{method.title()} correlation",
        "why": ("linear association between two numeric variables" if method == "pearson" else
                "monotonic association on ranks — robust to outliers and non-linearity"),
        "n_used": n, "n_dropped": int(len(df) - n),
        "statistic": {"r": num(r), "df": n - 2, "p": _p(p)},
        "effect_size": {"name": "r", "value": num(r), "ci95": ci,
                        "work": f"Fisher z = atanh(r) = {num(z)}, SE = 1/√(n−3) = {num(se)}; "
                                "CI = tanh(z ± 1.96·SE)"
                                + (" (an approximation for Spearman)" if method == "spearman"
                                   else "")},
        "assumptions": [],
        "reading": ("r measures how closely the two move together; it does not show that one "
                    "causes the other."),
        "code_r": f"{_r_read(shown)}\ncor.test(d${_r_col(cx)}, d${_r_col(cy)}, method = \"{method}\")",
        "code_python": (f"import pandas as pd\nfrom scipy import stats\n{_py_read(shown)}\n"
                        f"d = d[[{cx!r}, {cy!r}]].apply(pd.to_numeric, errors='coerce').dropna()\n"
                        f"print(stats.{method}r(d[{cx!r}], d[{cy!r}]))"),
    }
    if method == "pearson":
        far = (np.abs(a - a.mean()) > 3 * a.std(ddof=1)) | (np.abs(b - b.mean()) > 3 * b.std(ddof=1))
        out["assumptions"].append({
            "check": "points more than 3 sd from the mean on either variable",
            "result": f"{int(far.sum())}",
            "meaning": ("none" if not far.any() else
                        "outliers can move Pearson's r a lot; compare with method='spearman' "
                        "(they were not removed)")})
    return out


# ── regression ───────────────────────────────────────────────────────────────────────────────

_FUNCS = {"C", "I", "Q"}
_NP_FUNCS = {"log", "sqrt"}
_OPS = {"~", "+", "-", "*", ":", "(", ")", "/", "**", ",", ".", "==", "!=", "<", ">", "<=", ">="}


def check_formula(formula: str, columns: "list[str]") -> "list[str]":
    """The columns a formula names, after checking every token: only column names, numbers,
    C(), I(), Q("column"), np.log, np.sqrt and the formula operators. patsy evaluates a formula
    as Python, so anything else — an attribute, a call, a subscript, a keyword — is refused
    before it is evaluated."""
    if formula.count("~") != 1:
        raise ToolError("formula needs exactly one '~': outcome ~ predictors, e.g. "
                        "\"score ~ age + C(group)\"")
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(formula).readline)
                if t.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER,
                                  tokenize.INDENT, tokenize.DEDENT)]
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        raise ToolError(f"cannot read the formula: {exc}") from None
    named: "list[str]" = []
    colset = set(columns)
    i = 0
    while i < len(toks):
        t = toks[i]
        nxt = toks[i + 1].string if i + 1 < len(toks) else ""
        if t.type == tokenize.NAME:
            if t.string == "np":
                if not (nxt == "." and i + 3 < len(toks) and toks[i + 2].string in _NP_FUNCS
                        and toks[i + 3].string == "("):
                    raise ToolError("only np.log(...) and np.sqrt(...) are allowed from numpy")
                i += 3
                continue
            if t.string in _FUNCS and nxt == "(":
                if t.string == "Q":
                    if not (i + 3 < len(toks) and toks[i + 2].type == tokenize.STRING
                            and toks[i + 3].string == ")"):
                        raise ToolError('Q() takes one quoted column name: Q("my column")')
                    name = toks[i + 2].string[1:-1]
                    if name not in colset:
                        raise ToolError(f"Q({toks[i + 2].string}) names no column in the file")
                    named.append(name)
                    i += 4
                    continue
                i += 1
                continue
            if keyword.iskeyword(t.string) or t.string.startswith("__"):
                raise ToolError(f"{t.string!r} is not allowed in a formula: use column names, "
                                "C(), I(), Q(), np.log and np.sqrt")
            if t.string not in colset:
                close = __import__("difflib").get_close_matches(t.string, columns, n=3)
                raise ToolError(f"the formula names {t.string!r}, which is not a column"
                                + (f" — closest: {', '.join(close)}" if close else "")
                                + ". Allowed: column names, C(), I(), Q(\"name\"), np.log, "
                                  "np.sqrt.")
            if nxt == "(" or nxt == "." or nxt == "[":
                raise ToolError(f"{t.string} is a column; it cannot be called or indexed")
            named.append(t.string)
        elif t.type == tokenize.NUMBER:
            pass
        elif t.type == tokenize.STRING:
            if t.string[:1] not in "'\"":
                raise ToolError("only plain quoted strings are allowed in a formula")
        elif t.type == tokenize.OP:
            if t.string not in _OPS:
                raise ToolError(f"{t.string!r} is not allowed in a formula")
            if t.string == "." and not (i > 0 and toks[i - 1].string == "np"):
                raise ToolError("attribute access is not allowed in a formula")
        else:
            raise ToolError(f"{t.string!r} is not allowed in a formula")
        i += 1
    return list(dict.fromkeys(named))


def _r_formula(formula: str) -> str:
    f = re.sub(r"\bnp\.(log|sqrt)\(", r"\1(", formula)
    f = re.sub(r"\bC\(", "factor(", f)
    return re.sub(r"\bQ\((['\"])(.*?)\1\)", r"`\2`", f)


@register_tool("read_only")
def regression(file_path: str, formula: str, family: str = "gaussian") -> dict:
    """A regression from a formula: "outcome ~ predictor + C(category)". family "gaussian"
    (ordinary least squares), "binomial" (logistic; the outcome coded 0/1) or "poisson"
    (counts). Allowed in the formula: column names, C() for a categorical, I() for arithmetic,
    Q("column name") for a name with spaces, np.log, np.sqrt. Returns the coefficient table
    (estimate, SE, 95% CI, p, and exp(estimate) for logit and Poisson), n used and dropped,
    R squared or pseudo R squared, VIF per predictor (a warning above 5), a residual check for
    OLS (Breusch-Pagan) and events per variable for logit (a warning under 10), with R and
    Python code that reproduce it."""
    import patsy
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    family = str(family or "gaussian").strip().lower()
    aliases = {"ols": "gaussian", "linear": "gaussian", "logit": "binomial",
               "logistic": "binomial", "count": "poisson"}
    family = aliases.get(family, family)
    if family not in ("gaussian", "binomial", "poisson"):
        raise ToolError("family must be gaussian, binomial or poisson")
    df, path = tables.read_table(file_path)
    shown = tables.shown_path(path)
    named = check_formula(str(formula), list(df.columns))
    data = pd.DataFrame(index=df.index)
    for col in named:
        vals = tables.numeric(df[col])
        present = ~tables.is_missing(df[col])
        if present.sum() and vals[present].notna().mean() >= 0.95:
            data[col] = vals
        else:
            data[col] = df[col].where(present, None)
    env = patsy.EvalEnvironment([{"np": np}])
    try:
        yv, X = patsy.dmatrices(str(formula), data, eval_env=env, return_type="dataframe",
                                NA_action="drop")
    except patsy.PatsyError as exc:
        raise ToolError(f"the formula could not be built: {' '.join(str(exc).split())[:300]}") from None
    if yv.shape[1] != 1:
        raise ToolError("the outcome is not numeric: code it as a number (0/1 for logistic), or "
                        "write it as I(column == 'level')")
    y = yv.iloc[:, 0]
    n_used, n_dropped = int(len(y)), int(len(df) - len(y))
    if n_used <= X.shape[1]:
        raise ToolError(f"only {n_used} complete row(s) for {X.shape[1]} coefficients")
    try:
        if family == "gaussian":
            fit = sm.OLS(y, X).fit()
        elif family == "binomial":
            if not set(np.unique(y)) <= {0.0, 1.0}:
                raise ToolError(f"logistic regression needs the outcome coded 0/1; "
                                f"{yv.columns[0]} has other values")
            fit = sm.Logit(y, X).fit(disp=0)
        else:
            if (y < 0).any() or not (y == y.round()).all():
                raise ToolError("Poisson regression needs a count outcome (whole numbers, 0 or more)")
            fit = sm.Poisson(y, X).fit(disp=0)
    except ToolError:
        raise
    except Exception as exc:   # perfect separation, a singular matrix
        raise ToolError(f"the model could not be fitted: {' '.join(str(exc).split())[:300]}. "
                        "Check for a predictor that perfectly predicts the outcome, or two "
                        "predictors that carry the same information.") from None
    ci = fit.conf_int()
    rows = []
    for name in X.columns:
        row = {"term": name, "estimate": num(fit.params[name]), "se": num(fit.bse[name]),
               "ci95": [num(ci.loc[name, 0]), num(ci.loc[name, 1])], "p": _p(fit.pvalues[name])}
        if family != "gaussian":
            row["exp_estimate"] = num(math.exp(fit.params[name]))
            row["exp_ci95"] = [num(math.exp(ci.loc[name, 0])), num(math.exp(ci.loc[name, 1]))]
        rows.append(row)
    preds = [c for c in X.columns if c != "Intercept"]
    vif, warnings = {}, []
    if len(preds) >= 2:
        for i, c in enumerate(X.columns):
            if c == "Intercept":
                continue
            try:
                v = float(variance_inflation_factor(X.to_numpy(), i))
            except Exception:
                v = float("inf")
            vif[c] = num(v)
            if v > 5:
                warnings.append(f"VIF of {c} is {num(v)} (above 5): it is strongly predicted by "
                                "the other predictors, so its coefficient is unstable")
    out = {"file": shown, "formula": str(formula), "family": family,
           "test": {"gaussian": "ordinary least squares regression",
                    "binomial": "logistic regression (logit)",
                    "poisson": "Poisson regression"}[family],
           "why": f"family={family}", "n_used": n_used, "n_dropped": n_dropped,
           "coefficients": rows, "vif": vif or "needs two or more predictors"}
    if family == "gaussian":
        out["r_squared"], out["adj_r_squared"] = num(fit.rsquared), num(fit.rsquared_adj)
        out["statistic"] = {"F": num(fit.fvalue), "df": [num(fit.df_model), num(fit.df_resid)],
                            "p": _p(fit.f_pvalue)}
        _lm, bp_p, _f, _fp = het_breuschpagan(fit.resid, X)
        out["assumptions"] = [{"check": "constant residual variance (Breusch–Pagan)",
                               "result": f"p = {_p(bp_p)}",
                               "meaning": ("the residual spread changes with the predictors; "
                                           "use robust (HC3) standard errors"
                                           if bp_p < 0.05 else "no evidence against it")}]
    else:
        out["pseudo_r_squared"] = num(fit.prsquared)
        out["statistic"] = {"LR chi2": num(fit.llr), "df": num(fit.df_model),
                            "p": _p(fit.llr_pvalue)}
        out["assumptions"] = []
        out["exp_note"] = ("exp(estimate) is an odds ratio" if family == "binomial" else
                           "exp(estimate) is a rate ratio")
    if family == "binomial":
        events = int(min((y == 1).sum(), (y == 0).sum()))
        epv = events / max(1, len(preds))
        out["events_per_variable"] = num(epv)
        if epv < 10:
            warnings.append(f"{num(epv)} events per predictor (under 10): estimates may be "
                            "biased and unstable; use fewer predictors")
    out["warnings"] = warnings
    out["reading"] = ("Each coefficient is the change in the outcome (or its log-odds / log "
                      "rate) per unit of the predictor, holding the others fixed; it shows "
                      "association, not cause. " + CONSULT)
    rf = _r_formula(str(formula))
    r_fit = {"gaussian": f"lm({rf}, data = d)",
             "binomial": f"glm({rf}, family = binomial, data = d)",
             "poisson": f"glm({rf}, family = poisson, data = d)"}[family]
    out["code_r"] = f"{_r_read(shown)}\nm <- {r_fit}\nsummary(m)\nconfint.default(m)"
    py_fit = {"gaussian": "smf.ols", "binomial": "smf.logit", "poisson": "smf.poisson"}[family]
    out["code_python"] = (f"import numpy as np\nimport pandas as pd\n"
                          f"import statsmodels.formula.api as smf\n{_py_read(shown)}\n"
                          f"m = {py_fit}({str(formula)!r}, data=d).fit()\nprint(m.summary())")
    return out


# ── weighted_estimate ────────────────────────────────────────────────────────────────────────

@register_tool("read_only")
def weighted_estimate(file_path: str, variable: str, weight: str, by: str = "") -> dict:
    """For survey data with a weight column: the weighted mean (numeric variable) or weighted
    proportions (categorical), optionally within each group of `by`, plus the Kish effective
    sample size (sum w)^2 / sum w^2 and the design effect due to weighting. It does NOT give
    design-based standard errors for stratified or clustered samples — that needs the full
    design: the R `survey` code it returns does it once the design variables are filled in."""
    df, shown, cols = _load(file_path, variable, weight, by)
    v, w = cols[0], cols[1]
    b = cols[2] if len(cols) > 2 else None
    wt = _numeric_or_refuse(df, w)
    keep = wt.notna() & (wt > 0) & ~tables.is_missing(df[v])
    if b:
        keep &= ~tables.is_missing(df[b])
    bad_w = int((wt.notna() & (wt <= 0)).sum())
    d = df[keep].copy()
    d["_w"] = wt[keep]
    vals = tables.numeric(d[v])
    numeric_var = vals.notna().mean() >= 0.95 and vals.nunique() > 2
    if numeric_var:
        d = d[vals.notna()]
        d["_v"] = vals[vals.notna()]
    else:
        d["_v"] = d[v].astype(str).str.strip()
    if d.empty:
        raise ToolError(f"no rows have both {v} and a positive {w}")

    def estimate(part: pd.DataFrame) -> dict:
        ws = part["_w"].to_numpy(float)
        sw, sw2 = ws.sum(), (ws ** 2).sum()
        kish = sw * sw / sw2
        res = {"n": int(len(part)), "sum_w": num(sw), "kish_effective_n": num(kish),
               "design_effect_weighting": num(len(part) / kish),
               "work": f"n_eff = (Σw)² / Σw² = {num(sw)}² / {num(sw2)} = {num(kish)}; "
                       f"deff = n / n_eff = {len(part)} / {num(kish)} = {num(len(part) / kish)}"}
        if numeric_var:
            m = float((ws * part["_v"].to_numpy(float)).sum() / sw)
            res["weighted_mean"] = num(m)
            res["unweighted_mean"] = num(part["_v"].mean())
        else:
            props = part.groupby("_v")["_w"].sum() / sw
            res["weighted_proportions"] = {safe(k): num(p) for k, p in props.items()}
        return res

    out = {"file": shown, "variable": v, "weight": w,
           "test": "weighted " + ("mean" if numeric_var else "proportions"),
           "why": ("a weight column: each row counts in proportion to its weight. Kish's "
                   "effective n says how much the weighting costs in precision. Proper "
                   "standard errors for a complex sample (strata, clusters) need the full "
                   "design: run code_r with your design variables, or ask a consultant."),
           "n_used": int(len(d)), "n_dropped": int(len(df) - len(d))}
    if bad_w:
        out["dropped_note"] = f"{bad_w} row(s) had a weight of zero or less"
    if b:
        out["by"] = b
        out["groups"] = {safe(k): estimate(part) for k, part in d.groupby(b)}
        out["overall"] = estimate(d)
    else:
        out.update(estimate(d))
    rv, rw = _r_col(v), _r_col(w)
    svy = f"svymean(~{rv}, des, na.rm = TRUE)"
    if b:
        svy = f"svyby(~{rv}, ~{_r_col(b)}, des, svymean, na.rm = TRUE)"
    out["code_r"] = (f"library(survey)\n{_r_read(shown)}\n"
                     "# fill in your design: the cluster (PSU) and strata columns, or ids = ~1\n"
                     f"des <- svydesign(ids = ~cluster, strata = ~strata, weights = ~{rw}, "
                     "data = d, nest = TRUE)\n" + svy)
    out["code_python"] = (f"import numpy as np\nimport pandas as pd\n{_py_read(shown)}\n"
                          f"d = d.dropna(subset=[{v!r}, {w!r}])\nw = d[{w!r}]\n"
                          + (f"print(np.average(d[{v!r}], weights=w))\n" if numeric_var else
                             f"print(w.groupby(d[{v!r}]).sum() / w.sum())\n")
                          + "print('Kish n_eff:', w.sum() ** 2 / (w ** 2).sum())")
    return out
