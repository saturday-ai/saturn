"""
Power — sample size and power, from statsmodels.stats.power, rounded up, with the conventions
for each effect-size family labelled as conventions, not recommendations.
"""

from __future__ import annotations

import math

from packs._common.profile import num
from tools.toolspec import ToolError, register_tool

TESTS = ("t_independent", "t_paired", "two_proportions", "correlation", "anova", "chi_square")

# Cohen (1988): small / medium / large. Conventions for when nothing better is known — an
# effect size from pilot data or the literature is better than any of them.
_CONVENTIONS = {
    "t_independent": ("Cohen's d", (0.2, 0.5, 0.8)),
    "t_paired": ("Cohen's d of the differences (d_z)", (0.2, 0.5, 0.8)),
    "two_proportions": ("Cohen's h", (0.2, 0.5, 0.8)),
    "correlation": ("r", (0.1, 0.3, 0.5)),
    "anova": ("Cohen's f", (0.1, 0.25, 0.4)),
    "chi_square": ("Cohen's w", (0.1, 0.3, 0.5)),
}
_ALT = {"two-sided": "two-sided", "two_sided": "two-sided", "two sided": "two-sided",
        "larger": "larger", "greater": "larger", "smaller": "smaller", "less": "smaller"}


def _alt(alternative: str) -> str:
    a = _ALT.get(str(alternative or "two-sided").strip().lower())
    if a is None:
        raise ToolError("alternative must be two-sided, greater or less")
    return a


def _effect(test: str, effect_size, p1, p2) -> "tuple[float, str]":
    if test not in TESTS:
        raise ToolError(f"test must be one of {', '.join(TESTS)}, not {test!r}")
    if test == "two_proportions":
        if p1 is not None and p2 is not None and str(p1) != "" and str(p2) != "":
            from statsmodels.stats.proportion import proportion_effectsize

            p1, p2 = float(p1), float(p2)
            if not (0 < p1 < 1 and 0 < p2 < 1) or p1 == p2:
                raise ToolError("p1 and p2 must be different proportions between 0 and 1")
            h = abs(float(proportion_effectsize(p1, p2)))
            return h, f"h = |2·asin(√p1) − 2·asin(√p2)| = |2·asin(√{p1}) − 2·asin(√{p2})| = {num(h)}"
    try:
        es = abs(float(effect_size))
    except (TypeError, ValueError):
        es = 0.0
    if es <= 0:
        name = _CONVENTIONS[test][0]
        extra = " (or give p1 and p2)" if test == "two_proportions" else ""
        raise ToolError(f"effect_size must be a {name} above 0{extra}")
    if test == "correlation" and es >= 1:
        raise ToolError("a correlation effect size is r, between 0 and 1")
    return es, ""


def _convention(test: str) -> str:
    name, (s, m, l) = _CONVENTIONS[test]
    return (f"Cohen's (1988) conventions for {name}: small {s}, medium {m}, large {l}. These "
            "are conventions, not recommendations — an effect size from pilot data or the "
            "literature is better.")


def _solve(test, es, alpha, power, n, ratio, alt, groups, df) -> "tuple[float, str]":
    """statsmodels' solve_power for the one unknown (n or power). Returns (value, the call)."""
    from statsmodels.stats import power as pw

    kw = {"effect_size": es, "alpha": alpha, "power": power}
    if test == "t_independent":
        kw.update(nobs1=n, ratio=ratio, alternative=alt)
        return pw.TTestIndPower().solve_power(**kw), f"TTestIndPower().solve_power({_kw(kw)})"
    if test == "t_paired":
        kw.update(nobs=n, alternative=alt)
        return pw.TTestPower().solve_power(**kw), f"TTestPower().solve_power({_kw(kw)})"
    if test == "two_proportions":
        kw.update(nobs1=n, ratio=ratio, alternative=alt)
        return pw.NormalIndPower().solve_power(**kw), f"NormalIndPower().solve_power({_kw(kw)})"
    if test == "anova":
        k = int(groups or 0)
        if k < 2:
            raise ToolError("anova needs groups: the number of groups (2 or more)")
        kw.update(nobs=None if n is None else n * k, k_groups=k)
        return pw.FTestAnovaPower().solve_power(**kw), f"FTestAnovaPower().solve_power({_kw(kw)})"
    if test == "chi_square":
        d = int(df or 0)
        if d < 1:
            raise ToolError("chi_square needs df: (rows − 1) × (columns − 1) of the table")
        kw.update(nobs=n, n_bins=d + 1)
        return pw.GofChisquarePower().solve_power(**kw), f"GofChisquarePower().solve_power({_kw(kw)})"
    raise AssertionError(test)


def _kw(kw: dict) -> str:
    return ", ".join(f"{k}={num(v) if isinstance(v, float) else v!r}" for k, v in kw.items())


def _correlation_n(r, alpha, power, alt) -> "tuple[float, str]":
    from scipy.stats import norm

    za = norm.ppf(1 - alpha / 2) if alt == "two-sided" else norm.ppf(1 - alpha)
    zb = norm.ppf(power)
    c = math.atanh(r)
    n = ((za + zb) / c) ** 2 + 3
    return n, (f"Fisher z: n = ((z_α + z_β) / atanh(r))² + 3 = (({num(za)} + {num(zb)}) / "
               f"{num(c)})² + 3 = {num(n)}")


def _correlation_power(r, alpha, n, alt) -> "tuple[float, str]":
    from scipy.stats import norm

    za = norm.ppf(1 - alpha / 2) if alt == "two-sided" else norm.ppf(1 - alpha)
    zb = math.atanh(r) * math.sqrt(n - 3) - za
    pw = float(norm.cdf(zb))
    return pw, f"Fisher z: power = Φ(atanh(r)·√(n−3) − z_α) = Φ({num(zb)}) = {num(pw)}"


def _checked(alpha, power=None) -> None:
    if not 0 < float(alpha) < 1:
        raise ToolError("alpha must be between 0 and 1 (e.g. 0.05)")
    if power is not None and not 0 < float(power) < 1:
        raise ToolError("power must be between 0 and 1 (e.g. 0.8)")


@register_tool("read_only")
def sample_size(test: str, effect_size: float = 0.0, alpha: float = 0.05, power: float = 0.8,
                ratio: float = 1.0, alternative: str = "two-sided", p1: "float | None" = None,
                p2: "float | None" = None, groups: int = 0, df: int = 0) -> dict:
    """The sample size a study needs, rounded up. test is one of: t_independent (effect_size =
    Cohen's d), t_paired (d of the differences), two_proportions (give p1 and p2, or Cohen's h
    as effect_size), correlation (r), anova (Cohen's f, plus groups), chi_square (Cohen's w,
    plus df). ratio = n2/n1 for two groups. alternative: two-sided, greater or less. Returns n
    per group, the total, the inputs, the statsmodels call (work) and Cohen's conventions for
    the effect size, labelled as conventions."""
    test = str(test).strip().lower()
    es, h_work = _effect(test, effect_size, p1, p2)
    alt = _alt(alternative)
    _checked(alpha, power)
    alpha, power, ratio = float(alpha), float(power), float(ratio or 1.0)
    if ratio <= 0:
        raise ToolError("ratio must be above 0 (n2 / n1)")
    if test == "correlation":
        n, work = _correlation_n(es, alpha, power, alt)
        n_total = math.ceil(n - 1e-9)
        per = {"total": n_total}
    else:
        n, work = _solve(test, es, alpha, power, None, ratio, alt, groups, df)
        n = float(n)
        if test in ("t_independent", "two_proportions"):
            n1 = math.ceil(n - 1e-9)
            n2 = math.ceil(n1 * ratio - 1e-9)
            per, n_total = {"group_1": n1, "group_2": n2}, n1 + n2
        elif test == "t_paired":
            n_total = math.ceil(n - 1e-9)
            per = {"pairs": n_total}
        elif test == "anova":
            k = int(groups)
            each = math.ceil(n / k - 1e-9)
            per, n_total = {"per_group": each, "groups": k}, each * k
        else:
            n_total = math.ceil(n - 1e-9)
            per = {"total": n_total}
    return {"test": test, "n": per, "total_n": n_total, "exact_n": num(n, 6),
            "inputs": {"effect_size": num(es), "alpha": alpha, "power": power,
                       "ratio": ratio, "alternative": alt, "groups": groups or None,
                       "df": df or None},
            "work": (h_work + "; " if h_work else "") + work
                    + " — rounded up to whole participants",
            "convention": _convention(test)}


@register_tool("read_only")
def power_for_n(test: str, effect_size: float = 0.0, n: int = 0, alpha: float = 0.05,
                ratio: float = 1.0, alternative: str = "two-sided", p1: "float | None" = None,
                p2: "float | None" = None, groups: int = 0, df: int = 0) -> dict:
    """The power a study of a given size has: the inverse of sample_size, same tests and effect
    sizes. n is per group for t_independent, two_proportions and anova; pairs for t_paired;
    the total for correlation and chi_square."""
    test = str(test).strip().lower()
    es, h_work = _effect(test, effect_size, p1, p2)
    alt = _alt(alternative)
    _checked(alpha)
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 0
    if n < 4:
        raise ToolError("n must be a sample size of 4 or more")
    alpha, ratio = float(alpha), float(ratio or 1.0)
    if test == "correlation":
        pw, work = _correlation_power(es, alpha, n, alt)
    else:
        pw, work = _solve(test, es, alpha, None, n, ratio, alt, groups, df)
    return {"test": test, "power": num(float(pw), 3), "n": n,
            "inputs": {"effect_size": num(es), "alpha": alpha, "ratio": ratio,
                       "alternative": alt, "groups": groups or None, "df": df or None},
            "work": (h_work + "; " if h_work else "") + work,
            "convention": _convention(test)}
