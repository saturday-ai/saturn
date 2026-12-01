"""
The TriKinetics DAM monitor file reader (MonitorNN.txt / CtNN.txt) the flysleep tools share.

Layout, as Rethomics' damr reads it (R/aaa.R, R/read-dam-file.R — read 2026-12-01; the
TriKinetics notes PDF was unreachable): 42 tab-separated columns, no header —
  1 index · 2 date ("15 Nov 19", %d %b %y) · 3 time (%H:%M:%S) · 4 status (1 = a reading
  damr keeps) · 5–10 system columns (8 is the data type on a DAM5; "TA" rows are dropped) ·
  11–42 the 32 channels' counts.
Rows whose status is not 1 are counted and their counts treated as missing (never as zero,
which would read as sleep). A duplicate timestamp keeps its first row, as damr does.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import numpy as np

from packs._common import tables
from tools.toolspec import ToolError

DAMR = "https://github.com/rethomics/damr/blob/master/R/aaa.R"
N_CHANNELS = 32
_DATE_FORMATS = ("%d %b %y", "%d %b %Y", "%Y-%m-%d", "%d-%m-%y", "%d-%m-%Y")


def _stamp(date: str, time: str, row: int) -> datetime:
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(f"{date.strip()} {time.strip()}", f"{fmt} %H:%M:%S")
        except ValueError:
            continue
    raise ToolError(f"row {row}: cannot read the date and time {date!r} {time!r} — a DAM file "
                    "has dates like '15 Nov 19' and times like '10:00:00'")


class Dam:
    """A parsed DAM file: `times` (datetimes, one per bin), `counts` (bins × 32, NaN for a
    reading whose status was not 1), the bin length in minutes."""

    def __init__(self, path, times, counts, bin_min, bad_status):
        self.path, self.times, self.counts = path, times, counts
        self.bin_min, self.bad_status = bin_min, bad_status

    @property
    def end(self) -> datetime:
        return self.times[-1] + timedelta(minutes=self.bin_min)

    def monitor(self) -> str:
        m = re.search(r"(?:Monitor|Ct|M)(\d+)", self.path.stem, re.IGNORECASE)
        return m.group(1) if m else self.path.stem


def read(file_path: str) -> Dam:
    path = tables.resolve_input(file_path)
    if path.stat().st_size / 1e6 > tables.max_mb():
        raise ToolError(f"{path.name} is over {tables.max_mb():g} MB: split it by date first")
    times, counts, bad, seen = [], [], 0, set()
    with open(path, encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            cells = line.rstrip("\r\n").split("\t")
            if len(cells) < 10 + N_CHANNELS:
                raise ToolError(f"{path.name} row {n} has {len(cells)} tab-separated columns, "
                                f"not the 42 of a DAM monitor file (index, date, time, status, "
                                f"6 system columns, 32 channels — {DAMR})")
            if cells[7].strip() == "TA":
                continue
            t = _stamp(cells[1], cells[2], n)
            if t in seen:
                continue
            seen.add(t)
            try:
                vals = [float(c) for c in cells[10:10 + N_CHANNELS]]
            except ValueError:
                raise ToolError(f"{path.name} row {n}: a channel count is not a number") from None
            if cells[3].strip() != "1":
                bad += 1
                vals = [np.nan] * N_CHANNELS
            times.append(t)
            counts.append(vals)
    if len(times) < 3:
        raise ToolError(f"{path.name} has fewer than 3 readings")
    steps = {(b - a) for a, b in zip(times, times[1:])}
    step = times[1] - times[0]
    if len(steps) != 1:
        at = next(i for i, (a, b) in enumerate(zip(times, times[1:]), start=2) if b - a != step)
        raise ToolError(f"{path.name}: irregular bins — readings are {step} apart until reading "
                        f"{at} ({times[at - 1]:%Y-%m-%d %H:%M}), which is {times[at - 1] - times[at - 2]} "
                        "after the one before. Split the file there or fill the gap.")
    bin_min = step.total_seconds() / 60
    if bin_min <= 0 or bin_min != int(bin_min):
        raise ToolError(f"{path.name}: bins of {step} — a whole number of minutes is needed")
    return Dam(path, times, np.array(counts, dtype=float), int(bin_min), bad)


def parse_channels(text: str) -> "list[int]":
    """'1-8,12' -> [1..8, 12]; empty -> all 32."""
    text = str(text or "").strip()
    if not text:
        return list(range(1, N_CHANNELS + 1))
    out = []
    for part in text.split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not m:
            raise ToolError(f"channels: cannot read {part!r} — write e.g. '1-16' or '1,3,5'")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if not 1 <= a <= b <= N_CHANNELS:
            raise ToolError(f"channels run 1–{N_CHANNELS}; {part!r} is outside that")
        out += range(a, b + 1)
    return sorted(set(out))


def parse_groups(text: str) -> "dict[str, list[int]]":
    """'genotypeA:1-16;genotypeB:17-32' -> {name: channels}."""
    out = {}
    for part in str(text or "").split(";"):
        if not part.strip():
            continue
        if ":" not in part:
            raise ToolError("groups look like 'genotypeA:1-16;genotypeB:17-32'")
        name, chans = part.split(":", 1)
        out[name.strip()] = parse_channels(chans)
    return out


def dead_after(times, col: np.ndarray, end: datetime) -> "datetime | None":
    """The time of a channel's last count when nothing follows for the final 24 h of the
    recording (a fly that died); None otherwise."""
    active = np.nonzero(np.nan_to_num(col) > 0)[0]
    if not len(active):
        return None
    last = times[active[-1]]
    return last if end - last >= timedelta(hours=24) else None
