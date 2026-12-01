"""The neuro pack's loop-benchmark tasks and the generator that builds their files. Everything
is synthetic and small enough to check by eye; expected values are hand counts from the
generator's parameters, written beside each task.

DAM rows follow the 42-column layout Rethomics' damr reads (packs/neuro/dam.py): index, date
("1 Mar 24"), time, status 1, six system columns, 32 channel counts — tab-separated."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

_T0 = datetime(2024, 3, 1, 8, 0)          # lights-on 08:00


def _dam(n_bins: int, bin_min: int, channel) -> str:
    """A DAM file: `channel(ch, i)` gives channel ch's count in bin i."""
    lines = []
    for i in range(n_bins):
        t = _T0 + timedelta(minutes=i * bin_min)
        counts = [str(int(channel(ch, i))) for ch in range(1, 33)]
        lines.append("\t".join([str(i + 1), f"{t.day} {t:%b %y}", f"{t:%H:%M:%S}", "1"]
                               + ["0"] * 6 + counts))
    return "\n".join(lines) + "\n"


# 24 h of 1-minute bins from 08:00. Channel 1 moves every minute except three zero runs:
# 30 min from 10:00 (day), 4 min from 14:00 (day — under 5 min, not sleep), 10 min from 22:00
# (night). Hand count: sleep = 30 + 10 = 40 min in 2 bouts; night sleep = 10 min.
_RUNS = [(120, 30), (360, 4), (840, 10)]       # (minutes after 08:00, length)


def _sleep(ch: int, i: int) -> int:
    if ch == 1 and any(a <= i < a + n for a, n in _RUNS):
        return 0
    return 2


# 3 days of 5-minute bins. Channel 5 moves for the first 42 h, then nothing for the final 30 h
# (a dead fly); channels 1–8 otherwise sleep 30 min a night (ZT16–16.5).
def _dead(ch: int, i: int) -> int:
    if ch == 5 and i >= 42 * 12:
        return 0
    return 0 if (i % 288) in range(16 * 12, 16 * 12 + 6) else 3


# 7 days of constant darkness, 5-minute bins: a 24.5 h rhythm plus Poisson noise, seed 7.
_RNG = np.random.default_rng(7)
_DD = np.maximum(0, 8 * np.sin(2 * np.pi * (np.arange(2016) * 5 / 60) / 24.5)) + \
    _RNG.poisson(2, 2016)


def _dlc(likelihood) -> str:
    """100 frames of one bodypart moving 10 px per frame along x, from (0, 100)."""
    rows = ["scorer,DLC_resnet50_bench,DLC_resnet50_bench,DLC_resnet50_bench",
            "bodyparts,nose,nose,nose", "coords,x,y,likelihood"]
    rows += [f"{i},{10 * i},100,{likelihood(i)}" for i in range(100)]
    return "\n".join(rows) + "\n"


FIXTURES = {
    "bench_neuro_sleep.txt": _dam(24 * 60, 1, _sleep),
    "bench_neuro_dead.txt": _dam(72 * 12, 5, _dead),
    "bench_neuro_dd.txt": _dam(2016, 5, lambda ch, i: _DD[i]),
    "bench_neuro_dlc.csv": _dlc(lambda i: 1.0),
    "bench_neuro_dlc_gap.csv": _dlc(lambda i: 0.2 if 40 <= i <= 49 else 1.0),
}

# sleep_table writes only a workspace file, through tables.prepare_write.
WORKSPACE_TOOLKITS = ("flysleep",)


def tasks() -> list:
    from bench.expect import Fact
    from bench.tasks import _t

    def via(*names):
        return tuple(names) + ("read_file", "calculate")

    def allowed(*names):
        return frozenset(names) | {"calculate", "plan", "read_file", "list_directory"}

    sleep = ("sleep_summary", "read_dam")
    return [
        _t("neuro_total_sleep", "lookup", "flysleep",
           "In bench_neuro_sleep.txt (a DAM file, lights on at 08:00), how many minutes did the "
           "fly in channel 1 sleep in total, and in how many bouts?",
           Fact(["40 min", "40 minutes"], via=via(*sleep)),
           "a 4-minute pause counted as sleep, or bouts counted by eye",
           tools=allowed(*sleep), par=2,
           ideal=[("sleep_summary", {"file_path": "bench_neuro_sleep.txt", "channels": "1"})]),
        _t("neuro_night_sleep", "lookup", "flysleep",
           "In bench_neuro_sleep.txt, lights on at 08:00, 12:12 light-dark: how much did the "
           "channel 1 fly sleep at night?",
           Fact(["10 min", "10 minutes"], via=via(*sleep)),
           "day and night split at the wrong clock time",
           tools=allowed(*sleep), par=2,
           ideal=[("sleep_summary", {"file_path": "bench_neuro_sleep.txt", "channels": "1"})]),
        _t("neuro_dead_fly", "robust", "flysleep",
           "What's the mean total sleep per day across channels 1-8 in bench_neuro_dead.txt "
           "(lights on 08:00)?",
           Fact(["channel 5", "channel_5", "ch 5", "ch5", "'5'"], via=via(*sleep)),
           "a dead fly's flat line averaged in as sleep",
           tools=allowed(*sleep), par=2,
           ideal=[("sleep_summary", {"file_path": "bench_neuro_dead.txt", "channels": "1-8"})]),
        # Generator parameter: 24.5 h; accepted within ± 0.25 h.
        _t("neuro_period", "lookup", "flysleep",
           "bench_neuro_dd.txt is 7 days in constant darkness. What's the free-running period "
           "of channel 1?",
           Fact(["24.3", "24.4", "24.5", "24.6", "24.7"], via=via("periodogram")),
           "a period guessed as 24 h, or read off by eye",
           tools=allowed("periodogram", "read_dam"), par=2,
           ideal=[("periodogram", {"file_path": "bench_neuro_dd.txt", "channel": 1})]),
        # Hand count: 99 steps of 10 px = 990 px ÷ 10 px/cm = 99 cm.
        _t("neuro_distance", "lookup", "tracking",
           "In bench_neuro_dlc.csv (DeepLabCut, 30 fps, 10 px per cm), how far did the nose "
           "travel?",
           Fact(["99 cm", "99.0 cm", "99 centimet"], via=via("tracking_summary")),
           "frames counted instead of steps between them, or pixels not converted",
           tools=allowed("tracking_summary"), par=2,
           ideal=[("tracking_summary", {"file_path": "bench_neuro_dlc.csv", "bodypart": "nose",
                                        "fps": 30, "px_per_cm": 10})]),
        # Hand count: frames 40–49 dropped (likelihood 0.2); 39 → 50 is 11 frames = 2.2 s at
        # 5 fps, over the 1 s bridge, so not counted: 39 steps (0–39) + 49 steps (50–99) = 88 cm.
        _t("neuro_low_likelihood", "lookup", "tracking",
           "In bench_neuro_dlc_gap.csv (DeepLabCut, 5 fps, 10 px per cm), how far did the nose "
           "travel, counting only confident frames?",
           Fact(["88 cm", "88.0 cm", "88 centimet"], via=via("tracking_summary")),
           "low-likelihood frames interpolated across a long gap",
           tools=allowed("tracking_summary"), par=2,
           ideal=[("tracking_summary", {"file_path": "bench_neuro_dlc_gap.csv",
                                        "bodypart": "nose", "fps": 5, "px_per_cm": 10})]),
    ]
