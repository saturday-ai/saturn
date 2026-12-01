"""
Tracking — DeepLabCut pose output: distance, speed, immobility and time in a region.

A DLC CSV has three header rows — scorer, bodyparts, coords (x, y, likelihood) — then one row
per frame. Frames below `likelihood_min` are dropped and counted, never interpolated. Distance
is the sum of straight steps between consecutive kept frames, and is not counted across a gap
longer than 1 s (MAX_GAP_S): what the animal did while untracked is unknown.
"""

from __future__ import annotations

import csv
import io
import re

import numpy as np

from packs._common import tables
from packs._common.profile import num
from tools.toolspec import ToolError, register_tool

MAX_GAP_S = 1.0
DLC = "https://deeplabcut.github.io/DeepLabCut/docs/standardDeepLabCut_UserGuide.html"


def read_dlc(file_path: str):
    """(bodyparts, {bodypart: (x, y, likelihood) arrays}, path) from a DLC CSV."""
    path = tables.resolve_input(file_path)
    if path.stat().st_size / 1e6 > tables.max_mb():
        raise ToolError(f"{path.name} is over {tables.max_mb():g} MB")
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8", errors="replace"))))
    head = {r[0].strip().lower(): i for i, r in enumerate(rows[:5]) if r}
    if not {"scorer", "bodyparts", "coords"} <= set(head):
        raise ToolError(f"{path.name} is not a DeepLabCut CSV: its first rows should be scorer, "
                        f"bodyparts and coords ({DLC})")
    if "individuals" in head:
        raise ToolError(f"{path.name} is a multi-animal DLC file (an `individuals` row): not "
                        "supported in this version")
    parts, coords = rows[head["bodyparts"]], rows[head["coords"]]
    data = [r for r in rows[head["coords"] + 1:] if r and any(c.strip() for c in r)]
    cols: dict = {}
    for j in range(1, len(parts)):
        cols.setdefault(parts[j].strip(), {})[coords[j].strip().lower()] = j
    out = {}
    for bp, c in cols.items():
        if not {"x", "y", "likelihood"} <= set(c):
            continue
        try:
            arr = np.array([[float(r[c["x"]] or "nan"), float(r[c["y"]] or "nan"),
                             float(r[c["likelihood"]] or "nan")] for r in data])
        except (ValueError, IndexError):
            raise ToolError(f"{path.name}: a value in the {bp} columns is not a number") from None
        out[bp] = arr
    if not out:
        raise ToolError(f"{path.name} has no bodypart with x, y and likelihood columns")
    return list(out), out, path


def _roi(text: str):
    t = str(text or "").strip().lower().replace(" ", "")
    if not t:
        return None, ""
    m = re.fullmatch(r"rect:(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)", t)
    if m:
        x0, y0, x1, y1 = map(float, m.groups())
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        return (lambda x, y: (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)), \
            f"rectangle x {num(x0)}–{num(x1)}, y {num(y0)}–{num(y1)} px"
    m = re.fullmatch(r"circle:(-?[\d.]+),(-?[\d.]+),([\d.]+)", t)
    if m:
        cx, cy, r = map(float, m.groups())
        return (lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 <= r * r), \
            f"circle centre ({num(cx)}, {num(cy)}) radius {num(r)} px"
    raise ToolError("roi must be 'rect:x0,y0,x1,y1' or 'circle:cx,cy,r' in pixels")


@register_tool("read_only")
def tracking_summary(file_path: str, bodypart: str, fps: float, px_per_cm: float,
                     likelihood_min: float = 0.9, roi: str = "",
                     immobile_cm_s: float = 0.5) -> dict:
    """From a DeepLabCut CSV, for one bodypart: total distance (cm), mean and median speed
    (cm/s), % of time immobile (speed below immobile_cm_s), % of frames dropped (likelihood
    below likelihood_min — dropped and counted, never interpolated; distance is not counted
    across a gap longer than 1 s). roi "rect:x0,y0,x1,y1" or "circle:cx,cy,r" (pixels) adds
    time in the region (s and %) and the number of entries."""
    parts, data, path = read_dlc(file_path)
    if bodypart not in data:
        raise ToolError(f"no bodypart {bodypart!r} in {path.name}; its bodyparts are "
                        f"{', '.join(parts)}")
    try:
        fps, ppc = float(fps), float(px_per_cm)
        lmin, still = float(likelihood_min), float(immobile_cm_s)
    except (TypeError, ValueError):
        raise ToolError("fps, px_per_cm, likelihood_min and immobile_cm_s must be numbers") from None
    if fps <= 0 or ppc <= 0:
        raise ToolError("fps and px_per_cm must be above 0")
    a = data[bodypart]
    n = len(a)
    keep = (a[:, 2] >= lmin) & ~np.isnan(a[:, 0]) & ~np.isnan(a[:, 1])
    kept = np.nonzero(keep)[0]
    dropped = n - len(kept)
    if len(kept) < 2:
        raise ToolError(f"only {len(kept)} frame(s) of {bodypart} have likelihood ≥ {lmin}")
    gaps = np.diff(kept) / fps                                  # seconds between kept frames
    step = np.hypot(np.diff(a[kept, 0]), np.diff(a[kept, 1])) / ppc
    bridged = gaps <= MAX_GAP_S + 1e-9
    dist = float(step[bridged].sum())
    speed = step[bridged] / gaps[bridged]
    t_counted = float(gaps[bridged].sum())
    immobile = float(gaps[bridged][speed < still].sum())
    out = {"file": tables.shown_path(path), "bodypart": bodypart, "frames": n,
           "frames_dropped": int(dropped), "dropped_pct": num(100 * dropped / n, 3),
           "distance_cm": num(dist), "mean_speed_cm_s": num(speed.mean()) if len(speed) else None,
           "median_speed_cm_s": num(np.median(speed)) if len(speed) else None,
           "immobile_pct": num(100 * immobile / t_counted, 3) if t_counted else None,
           "gaps_not_bridged": int((~bridged).sum()),
           "work": (f"distance = Σ √(Δx² + Δy²) ÷ {num(ppc)} px/cm over {int(bridged.sum())} "
                    f"steps between kept frames; {int((~bridged).sum())} step(s) across a gap "
                    f"over {MAX_GAP_S:g} s not counted; {dropped} frame(s) with likelihood "
                    f"< {lmin} dropped (not interpolated); speed = step ÷ its time at {num(fps)} "
                    f"fps; immobile = time in steps slower than {num(still)} cm/s.")}
    out["summary"] = (f"{bodypart} travelled {num(dist)} cm"
                      + (f"; {dropped} frame(s) dropped for low likelihood" if dropped else ""))
    if str(roi or "").strip():
        inside_fn, shape = _roi(roi)
        inside = inside_fn(a[kept, 0], a[kept, 1])
        entries = int(inside[0]) + int(((~inside[:-1]) & inside[1:]).sum())
        out["roi"] = {"region": shape, "time_s": num(inside.sum() / fps),
                      "time_pct_of_tracked": num(100 * inside.mean(), 3),
                      "entries": entries,
                      "rule": "time counts kept frames inside × 1/fps; an entry is a kept frame "
                              "inside after one outside (a first frame inside counts as one)"}
    return out
