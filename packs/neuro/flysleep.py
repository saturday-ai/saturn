"""
Fly sleep — DAM activity files: the file checked, sleep and bouts by the standard definition,
and free-running rhythms.

Sleep is a run of `min_inactivity_minutes` or more with zero counts (the standard Drosophila
definition: Shaw et al. 2000; Hendricks et al. 2000); every minute of the run is sleep. Days
are ZT days: ZT0 is lights-on, day is ZT0 to ZT<photoperiod>, night the rest.

How a bout is attributed (documented in every result's `work`):
  - its MINUTES count in the ZT day and phase each minute falls in, so a bout that crosses
    lights-off is split between day and night sleep;
  - the BOUT itself (its count and its full length) belongs to the ZT day and phase where it
    starts — a bout crossing clock midnight or ZT0 belongs to the ZT day it started in.
  - latency is minutes from lights-off to the first bout that starts at or after it; 0 when
    the fly is already asleep at lights-off.
A reading whose status was not 1 is missing, never zero: it can be neither sleep nor wake.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from packs._common import tables
from packs._common.profile import num
from packs.neuro import dam as damfile
from tools.toolspec import ToolError, register_tool

SLEEP_REF = "Shaw et al. 2000 (Science 287:834); Hendricks et al. 2000 (Neuron 25:129)"
MAX_DETAIL = 64     # channel-days listed one by one; past this, per-channel means only


def _clock(text: str) -> "tuple[int, int]":
    try:
        h, m = (int(x) for x in str(text or "08:00").strip().split(":"))
        assert 0 <= h < 24 and 0 <= m < 60
        return h, m
    except Exception:
        raise ToolError(f"lights_on must be a clock time like '08:00', not {text!r}") from None


def _when(text: str, what: str) -> "datetime | None":
    if not str(text or "").strip():
        return None
    try:
        return pd.Timestamp(str(text)).to_pydatetime()
    except Exception:
        raise ToolError(f"{what}: cannot read {text!r} as a date and time "
                        "(e.g. '2024-03-01 08:00')") from None


def runs(zero: np.ndarray) -> "list[tuple[int, int]]":
    """[start, end) of every run of True."""
    if not len(zero):
        return []
    z = np.concatenate([[False], zero, [False]]).astype(int)
    d = np.diff(z)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def bouts(col: np.ndarray, bin_min: int, min_inactivity: int) -> "list[tuple[int, int]]":
    """Sleep bouts as [start, end) bin indexes: runs of zero counts of min_inactivity minutes
    or more. A missing reading (NaN) breaks a run."""
    need = min_inactivity // bin_min
    return [(a, b) for a, b in runs(col == 0) if b - a >= need]


def _window(d: "damfile.Dam", lights_on: str, start: str, end: str) -> "tuple[datetime, int]":
    """(ZT0 of the first whole ZT day, number of whole ZT days) inside the data and window."""
    h, m = _clock(lights_on)
    lo = max(d.times[0], _when(start, "start") or d.times[0])
    hi = min(d.end, _when(end, "end") or d.end)
    zt0 = lo.replace(hour=h, minute=m, second=0, microsecond=0)
    if zt0 < lo:
        zt0 += timedelta(days=1)
    days = int((hi - zt0) // timedelta(days=1)) if hi > zt0 else 0
    if days < 1:
        raise ToolError(f"no whole ZT day (lights-on {h:02d}:{m:02d} to the next) inside "
                        f"{lo:%Y-%m-%d %H:%M} – {hi:%Y-%m-%d %H:%M}: the analysis needs at least "
                        "one; check lights_on, start and end")
    return zt0, days


def _check_definition(bin_min: int, min_inactivity) -> int:
    try:
        mi = int(min_inactivity)
    except (TypeError, ValueError):
        raise ToolError("min_inactivity_minutes must be a whole number of minutes") from None
    if mi < 1:
        raise ToolError("min_inactivity_minutes must be at least 1")
    if mi % bin_min:
        raise ToolError(f"the file has {bin_min}-minute bins, so sleep of {mi} minutes cannot be "
                        f"measured: min_inactivity_minutes must be a multiple of {bin_min}")
    return mi


def analyse(file_path, channels="", lights_on="08:00", photoperiod_hours=12, start="", end="",
            min_inactivity_minutes=5) -> dict:
    d = damfile.read(file_path)
    mi = _check_definition(d.bin_min, min_inactivity_minutes)
    photo = float(photoperiod_hours)
    if not 0 < photo < 24:
        raise ToolError("photoperiod_hours must be between 0 and 24")
    chans = damfile.parse_channels(channels)
    zt0, n_days = _window(d, lights_on, start, end)
    w_end = zt0 + timedelta(days=n_days)
    times = d.times
    idx = [i for i, t in enumerate(times) if zt0 <= t < w_end]
    lo_i, hi_i = idx[0], idx[-1] + 1
    b = d.bin_min
    rows, excluded = [], {}
    for ch in chans:
        col_all = d.counts[:, ch - 1]
        col = col_all[lo_i:hi_i]
        if np.nansum(col) == 0:
            excluded[ch] = "empty: zero counts throughout the window"
            continue
        dead = damfile.dead_after(times, col_all, d.end)
        if dead is not None and dead < w_end:
            excluded[ch] = (f"dead after {dead:%Y-%m-%d %H:%M}: no activity in the final 24 h "
                            "of the recording")
            continue
        asleep = np.zeros(len(col), dtype=bool)
        found = bouts(col, b, mi)
        for a, e in found:
            asleep[a:e] = True
        zt_min = np.array([(times[lo_i + i] - zt0).total_seconds() / 60 for i in range(len(col))])
        day_of = (zt_min // 1440).astype(int)
        in_day = (zt_min % 1440) < photo * 60
        for k in range(n_days):
            sel = day_of == k
            day_bouts = [(a, e) for a, e in found if day_of[a] == k]
            db = [(e - a) * b for a, e in day_bouts if in_day[a]]
            nb = [(e - a) * b for a, e in day_bouts if not in_day[a]]
            off = k * 1440 + photo * 60                       # lights-off, in ZT minutes
            off_i = int(np.searchsorted(zt_min, off))
            if off_i < len(col) and asleep[off_i] and day_of[off_i] == k:
                latency = 0
            else:
                first = [a for a, _e in found if zt_min[a] >= off and day_of[a] == k]
                latency = (zt_min[first[0]] - off) if first else None
            wake = sel & ~asleep & ~np.isnan(col)
            wake_min = int(wake.sum()) * b
            rows.append({
                "channel": ch, "day": k + 1,
                "date": f"{zt0 + timedelta(days=k):%Y-%m-%d}",
                "total_sleep_min": int((sel & asleep).sum()) * b,
                "day_sleep_min": int((sel & asleep & in_day).sum()) * b,
                "night_sleep_min": int((sel & asleep & ~in_day).sum()) * b,
                "day_bouts": len(db), "night_bouts": len(nb),
                "mean_day_bout_min": num(np.mean(db)) if db else None,
                "mean_night_bout_min": num(np.mean(nb)) if nb else None,
                "latency_min": num(latency) if latency is not None else None,
                "activity_per_waking_min": num(np.nansum(col[wake]) / wake_min) if wake_min else None,
            })
    work = (f"sleep = a run of {mi}+ minutes with zero counts ({SLEEP_REF}), every minute of it "
            f"sleep; {b}-minute bins, so a run of {mi // b}+ empty bins. ZT0 = lights-on "
            f"{_clock(lights_on)[0]:02d}:{_clock(lights_on)[1]:02d}; day = ZT0–{num(photo)}, "
            f"night = ZT{num(photo)}–24. Window: {zt0:%Y-%m-%d %H:%M} to "
            f"{w_end:%Y-%m-%d %H:%M} ({n_days} whole ZT day(s)). A bout's minutes count where "
            "they fall; the bout (count, length) belongs to the ZT day and phase it starts in. "
            "Latency: lights-off to the first bout starting at or after it (0 if already "
            "asleep). Excluded channels: "
            + (", ".join(f"{c} ({r.split(':')[0]})" for c, r in excluded.items()) or "none"))
    return {"dam": d, "rows": rows, "excluded": excluded, "work": work, "days": n_days,
            "zt0": zt0, "channels": chans}


_METRICS = ("total_sleep_min", "day_sleep_min", "night_sleep_min", "day_bouts", "night_bouts",
            "mean_day_bout_min", "mean_night_bout_min", "latency_min", "activity_per_waking_min")


def _means(rows: "list[dict]") -> dict:
    out = {}
    for m in _METRICS:
        vals = [r[m] for r in rows if r[m] is not None]
        out[m] = num(float(np.mean(vals))) if vals else None
    return out


@register_tool("read_only", untrusted=True)
def read_dam(file_path: str) -> dict:
    """Checks a TriKinetics DAM monitor file (MonitorNN.txt / CtNN.txt): the monitor, first and
    last reading, bin length (refused, with the row, if the bins are irregular), rows with a
    status other than 1, and per channel its total counts, whether it is EMPTY (zero
    throughout) and whether it is DEAD (no activity in the final 24 h — the likely time of
    death given). Never returns the count matrix."""
    d = damfile.read(file_path)
    chans = {}
    for ch in range(1, damfile.N_CHANNELS + 1):
        col = d.counts[:, ch - 1]
        total = float(np.nansum(col))
        dead = damfile.dead_after(d.times, col, d.end)
        chans[ch] = {"total_counts": num(total), "empty": total == 0,
                     **({"dead_after": f"{dead:%Y-%m-%d %H:%M}"} if dead else {})}
    return {"file": tables.shown_path(d.path), "monitor": d.monitor(),
            "first_reading": f"{d.times[0]:%Y-%m-%d %H:%M:%S}",
            "last_reading": f"{d.times[-1]:%Y-%m-%d %H:%M:%S}",
            "bin_minutes": d.bin_min, "readings": len(d.times),
            "status_not_ok_rows": d.bad_status, "channels": chans,
            "empty_channels": [c for c, v in chans.items() if v["empty"]],
            "dead_channels": [c for c, v in chans.items() if "dead_after" in v],
            "layout": f"42 tab-separated columns, as Rethomics' damr reads them ({damfile.DAMR})"}


@register_tool("read_only")
def sleep_summary(file_path: str, channels: str = "", lights_on: str = "08:00",
                  photoperiod_hours: float = 12, start: str = "", end: str = "",
                  min_inactivity_minutes: int = 5, groups: str = "") -> dict:
    """Sleep from a DAM file by the standard definition (a run of min_inactivity_minutes or
    more with zero counts), per channel per ZT day (ZT0 = lights_on): total, day (ZT0-12) and
    night sleep minutes, day and night bouts and mean bout length, sleep latency after
    lights-off, and activity per waking minute. Empty and dead channels are EXCLUDED and listed
    with the reason — never averaged in. channels: e.g. "1-16" (default all 32). groups:
    "genotypeA:1-16;genotypeB:17-32" adds each group's means. start / end narrow the window
    (only whole ZT days are used). `work` states the definition, ZT0, the window and the
    exclusions. sleep_table saves the per-day table to a CSV."""
    a = analyse(file_path, channels, lights_on, photoperiod_hours, start, end,
                min_inactivity_minutes)
    rows = a["rows"]
    by_ch = {}
    for r in rows:
        by_ch.setdefault(r["channel"], []).append(r)
    detail = len(rows) <= MAX_DETAIL
    out = {"file": tables.shown_path(a["dam"].path), "days": a["days"],
           "channels_analysed": len(by_ch),
           "excluded": {str(c): r for c, r in a["excluded"].items()},
           "per_channel": {str(c): ({"days": [{k: v for k, v in r.items() if k != "channel"}
                                              for r in rs]} if detail else {})
                           | {"mean_per_day": _means(rs)} for c, rs in by_ch.items()},
           "work": a["work"]}
    if detail:
        out["summary"] = [f"channel {r['channel']}, day {r['day']}: {r['total_sleep_min']} min "
                          f"of sleep ({r['day_sleep_min']} min by day, {r['night_sleep_min']} min "
                          f"at night) in {r['day_bouts'] + r['night_bouts']} bout(s)"
                          for r in rows]
    else:
        out["note"] = (f"{len(rows)} channel-days: per-channel means shown; sleep_table saves "
                       "every day")
    if a["excluded"]:
        out["exclusions"] = [f"channel {c} excluded — {r}" for c, r in a["excluded"].items()]
    if str(groups or "").strip():
        out["groups"] = {}
        for name, chans in damfile.parse_groups(groups).items():
            rs = [r for r in rows if r["channel"] in chans]
            out["groups"][name] = {"channels_used": sorted({r["channel"] for r in rs}),
                                   "excluded": [c for c in chans if c in a["excluded"]],
                                   "mean_per_channel_day": _means(rs)}
    if a["dam"].bad_status:
        out["status_note"] = (f"{a['dam'].bad_status} reading(s) had a status other than 1 and "
                              "count as missing, not as sleep")
    return out


@register_tool("side_effecting")
def sleep_table(file_path: str, out_file: str, channels: str = "", lights_on: str = "08:00",
                photoperiod_hours: float = 12, start: str = "", end: str = "",
                min_inactivity_minutes: int = 5) -> dict:
    """Saves sleep_summary's per-channel, per-ZT-day table to a CSV (out_file): channel, day,
    date and every sleep measure; excluded channels are listed as rows with their reason. The
    definition and window are written beside it in the result."""
    a = analyse(file_path, channels, lights_on, photoperiod_hours, start, end,
                min_inactivity_minutes)
    target = tables.prepare_write(out_file, "sleep_table", inputs=(a["dam"].path,))
    df = pd.DataFrame(a["rows"])
    ex = pd.DataFrame([{"channel": c, "excluded": r} for c, r in a["excluded"].items()])
    pd.concat([df, ex], ignore_index=True).to_csv(target, index=False)
    tables.finish_write(target, "sleep_table")
    return {"file": tables.shown_path(target), "rows": len(df),
            "excluded": {str(c): r for c, r in a["excluded"].items()}, "work": a["work"]}


# ── periodogram ──────────────────────────────────────────────────────────────────────────────

def chi_square(y: np.ndarray, bin_min: int, periods_h: np.ndarray, alpha: float) -> dict:
    """Sokolove & Bushell (1978), computed as zeitgebr (Rethomics) computes it
    (R/chi-sq-periodogram.R, read 2026-12-01): fold all N points at each period P (in bins) by
    index mod P; Mh is each phase's mean, M the grand mean; Qp = Σ(Mh − M)² · N · (N/P) /
    Σ(Xi − M)². The significance line is χ²(P) at α Šidák-corrected over the m periods
    tested, 1 − (1 − α)^(1/m). (The paper's df is P − 1; zeitgebr's P is kept for parity.)"""
    from scipy.stats import chi2

    m = len(periods_h)
    a_s = 1 - (1 - alpha) ** (1 / m)
    n = len(y)
    mean = y.mean()
    denom = ((y - mean) ** 2).sum()
    q, thr = np.zeros(m), np.zeros(m)
    for i, ph in enumerate(periods_h):
        p = int(round(ph * 60 / bin_min))
        if p < 2 or n < 2 * p:
            q[i], thr[i] = np.nan, np.nan
            continue
        phase = np.arange(n) % p
        mh = np.bincount(phase, weights=y, minlength=p) / np.bincount(phase, minlength=p)
        q[i] = ((mh - mean) ** 2).sum() * n * (n / p) / denom if denom else 0.0
        thr[i] = chi2.isf(a_s, p)
    return {"power": q, "threshold": thr, "corrected_alpha": a_s}


def lomb_scargle(y: np.ndarray, bin_min: int, periods_h: np.ndarray, alpha: float) -> dict:
    """scipy.signal.lombscargle; power normalised by the variance (Horne & Baliunas 1986), so
    with no rhythm it is about Exp(1); the significance line is where the false-alarm
    probability 1 − (1 − e^−z)^M equals α over the M periods tested (Scargle 1982)."""
    from scipy.signal import lombscargle

    t = np.arange(len(y)) * bin_min / 60.0
    yc = y - y.mean()
    var = yc.var()
    w = 2 * np.pi / periods_h
    p = lombscargle(t, yc, w) / var if var else np.zeros(len(w))
    m = len(periods_h)
    z = -np.log(1 - (1 - alpha) ** (1 / m))
    return {"power": p, "threshold": np.full(m, z), "corrected_alpha": alpha}


def _peaks(rel: np.ndarray, periods: np.ndarray, n: int = 3) -> "list[int]":
    good = ~np.isnan(rel)
    cand = [i for i in range(len(rel)) if good[i]
            and (i == 0 or not good[i - 1] or rel[i] >= rel[i - 1])
            and (i == len(rel) - 1 or not good[i + 1] or rel[i] >= rel[i + 1])]
    cand.sort(key=lambda i: -rel[i])
    out = []
    for i in cand:
        if all(abs(periods[i] - periods[j]) >= 1.0 for j in out):
            out.append(i)
        if len(out) == n:
            break
    return out


@register_tool("read_only")
def periodogram(file_path: str, channel: int, method: str = "chi_square",
                min_period_h: float = 18, max_period_h: float = 30, start: str = "",
                end: str = "", alpha: float = 0.01) -> dict:
    """The free-running period of one DAM channel (constant-darkness data): method
    "chi_square" (Sokolove & Bushell 1978) or "lomb_scargle", over periods min_period_h to
    max_period_h in 0.1 h steps. Returns the period with the most power above the significance
    line (alpha, default 0.01, corrected over the periods tested), whether it clears the line
    (`rhythmic`), its relative power, and the 3 strongest peaks."""
    method = str(method or "chi_square").strip().lower().replace("-", "_")
    if method not in ("chi_square", "lomb_scargle"):
        raise ToolError("method must be chi_square or lomb_scargle")
    d = damfile.read(file_path)
    try:
        ch = int(channel)
    except (TypeError, ValueError):
        raise ToolError("channel must be a number from 1 to 32") from None
    if not 1 <= ch <= damfile.N_CHANNELS:
        raise ToolError("channel must be a number from 1 to 32")
    lo, hi = float(min_period_h), float(max_period_h)
    if not 0 < lo < hi:
        raise ToolError("min_period_h must be above 0 and below max_period_h")
    s, e = _when(start, "start") or d.times[0], _when(end, "end") or d.end
    idx = [i for i, t in enumerate(d.times) if s <= t < e]
    if not idx:
        raise ToolError("no readings inside start – end")
    y = d.counts[idx[0]: idx[-1] + 1, ch - 1]
    if np.isnan(y).any():
        raise ToolError(f"{int(np.isnan(y).sum())} reading(s) in the window had a status other "
                        "than 1: narrow start / end to leave them out (gaps are not filled)")
    hours = len(y) * d.bin_min / 60
    if hours < 2 * hi:
        raise ToolError(f"{hours:.0f} h of data: a period of up to {hi:g} h needs at least two "
                        f"full cycles ({2 * hi:g} h)")
    periods = np.round(np.arange(lo, hi + 1e-9, 0.1), 2)
    res = (chi_square if method == "chi_square" else lomb_scargle)(y, d.bin_min, periods,
                                                                   float(alpha))
    rel = res["power"] - res["threshold"]
    top = _peaks(rel, periods)
    if not top:
        raise ToolError("no period could be tested: the window is too short")
    best = top[0]
    return {"file": tables.shown_path(d.path), "channel": ch, "method": method,
            "hours_of_data": num(hours), "bin_minutes": d.bin_min,
            "period_h": num(periods[best]), "power": num(res["power"][best]),
            "threshold": num(res["threshold"][best]),
            "relative_power": num(rel[best]), "rhythmic": bool(rel[best] > 0),
            "peaks": [{"period_h": num(periods[i]), "power": num(res["power"][i]),
                       "relative_power": num(rel[i]), "significant": bool(rel[i] > 0)}
                      for i in top],
            "work": (("chi-square periodogram (Sokolove & Bushell 1978, as zeitgebr computes "
                      "it): Qp = Σ(Mh − M)²·N·(N/P) / Σ(Xi − M)², line χ²(P)"
                      if method == "chi_square" else
                      "Lomb–Scargle (scipy), power / variance; line where the false-alarm "
                      "probability 1 − (1 − e^−z)^M equals α")
                     + f"; periods {lo:g}–{hi:g} h in 0.1 h steps ({len(periods)} tested); α = "
                     f"{alpha} corrected to {num(res['corrected_alpha'])} per period; relative "
                     "power = power − the significance line at that period.")}
