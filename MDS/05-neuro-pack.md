# `neuro` pack: activity, sleep and behavior data (MNI)

**For:** the Michigan Neuroscience Institute (executive director Ravi Allada; 170+ member
faculty). Emailed 2026-12-01 asking for two or three member labs to try a pilot, or a place to
show work.

**Read first:** `00-README.md`.

## Why this pack, and a caution

MNI is a network of very different labs, so no single pack fits "MNI". This spec targets the
two kinds of data most likely to come up first:

1. **Activity and sleep recordings from beam-break monitors.** Dr. Allada's own lab studies the
   molecular and circuit basis of sleep and circadian rhythms. Much of that field uses
   Drosophila in TriKinetics DAM monitors. **Confirm what the lab actually records before
   building `flysleep`.** If MNI points us to other labs, this toolkit may wait.
2. **Pose-tracking output (DeepLabCut CSVs).** This is common across rodent and fly behavior
   labs, and it's generic enough to be useful to whichever labs MNI names.

What makes both a fit: standard definitions (e.g. sleep = 5 or more minutes without
activity), simple but error-prone arithmetic over large files, and results a lab will want
to reproduce. A small model asked "how much did the flies sleep at night?" will guess, so
these tools compute.

## Dependencies (`pyproject.toml` extra `neuro`)

`pandas`, `numpy` (already a base dependency), `scipy` (Lomb–Scargle).

## Toolkits

### `flysleep`

#### `read_dam(file_path)`: `read_only`, `untrusted=True`

Parses a TriKinetics DAM monitor file (`MonitorNN.txt` or `CtNN.txt`).

**Verify the column layout from TriKinetics' DAMSystem documentation and a real file before
writing the parser.** Cross-check the R `damr` package's reader (Rethomics). The expected
layout is tab-separated: an index, date, time, a status column, several system columns, then
32 channel count columns. Treat that as a hypothesis to confirm, not a fact.

It returns:

- the monitor, the start and end timestamps, and the bin length (inferred from consecutive
  timestamps; refuse a file with irregular bins and name where it breaks)
- the number of rows with a non-OK status
- per channel:
  - total counts
  - whether it's **empty** (zero counts throughout)
  - whether it's **dead after** a time (no activity in the final 24 h, which suggests the fly
    died; give the time)

It never returns the raw count matrix; that's too large for the context.

#### `sleep_summary(file_path, channels="", lights_on="08:00", photoperiod_hours=12, start="", end="", min_inactivity_minutes=5, out_file="")`: `read_only`, or `side_effecting` when `out_file` is set

Split into two tools if one tool can't have two risk tiers: `sleep_summary` (read_only) and
`sleep_table` (writes the CSV). Check `@register_tool`. One tier per tool, so split.

- **Sleep** is a run of `min_inactivity_minutes` or more consecutive minutes with zero counts
  (the standard Drosophila definition: Shaw et al. 2000; Hendricks et al. 2000). Every minute
  of that run counts as sleep.
- Bins longer than 1 minute: refuse unless `min_inactivity_minutes` is a multiple of the bin
  length, and say how the definition was applied.

Per channel per day, aligned to `lights_on` as ZT0:

- total, day (ZT0–12) and night (ZT12–24) sleep minutes
- number of bouts and mean bout length, day and night separately
- **sleep latency**: minutes from lights-off to the first bout
- activity per waking minute
- **exclusions**: channels empty or dead in the window, listed with the reason. Never
  averaged in silently.

It also returns group means across channels, if the user passes channel groups as
`"genotypeA:1-16;genotypeB:17-32"`. `work` states the definition, ZT0, the window, and the
excluded channels.

#### `periodogram(file_path, channel, method="chi_square", min_period_h=18, max_period_h=30, start="", end="")`: `read_only`

For constant-darkness free-running rhythm data:

- **Chi-square periodogram** (Sokolove & Bushell 1978), with the significance line at
  α = 0.01. Implement from the paper's formula; verify against `zeitgebr` (Rethomics) on a
  synthetic sine plus noise series.
- **Lomb–Scargle** via `scipy.signal.lombscargle`.

It returns:

- the period with the most power and whether it clears the significance line
- the relative power
- the 3 strongest peaks
- `rhythmic`: yes or no, against the threshold

### `tracking`

#### `tracking_summary(file_path, bodypart, fps, px_per_cm, likelihood_min=0.9, roi="", immobile_cm_s=0.5)`: `read_only`

Reads a DeepLabCut CSV. It has 3 header rows (scorer, bodyparts, coords: x, y, likelihood);
detect it by those rows.

- Frames with likelihood below `likelihood_min` are dropped and counted, never interpolated
  silently. Distance isn't counted across a gap of more than 1 s.
- Returns, for the bodypart:
  - total distance (cm)
  - mean and median speed (cm/s)
  - % of time immobile (speed below `immobile_cm_s`)
  - % of frames dropped
- `roi` is `"rect:x0,y0,x1,y1"` or `"circle:cx,cy,r"` in pixels. When given, it also returns
  time in the ROI (s and %) and the number of entries.
- An unknown bodypart raises `ToolError` listing the bodyparts in the file.

## Toolkit declarations

```python
TOOLKITS = {
  "flysleep": Toolkit("Fly sleep", "DAM activity files: sleep, bouts, rhythms",
      pack="neuro",
      prompt=("- DAM activity files: read_dam checks the file; sleep and bout numbers come from "
              "sleep_summary and rhythms from periodogram, never your own counting. Say which "
              "channels were excluded and why.")),
  "tracking": Toolkit("Tracking", "DeepLabCut output: distance, speed, time in a region",
      pack="neuro",
      prompt="- Distances, speeds and time-in-region from pose-tracking files come from tracking_summary."),
}
MODULES = ("flysleep", "tracking")
```

## Benchmark tasks (`packs/neuro/bench.py`)

All fixtures are synthetic and built by a small generator in `bench.py`, so they can be read
and checked by eye.

| id | Query | Expected | Source |
|---|---|---|---|
| `neuro_total_sleep` | 1-min bins, 24 h, channel 1 active except planted zero runs of 30, 4 and 10 min (the 10 at night) | `40` minutes total, 2 bouts (the 4-min run isn't sleep) | hand count from the fixture definition |
| `neuro_night_sleep` | same file, lights on 08:00 | night sleep `10` minutes | hand count |
| `neuro_dead_fly` (robust) | channel 5 goes flat for its final 30 h | the answer excludes channel 5 and says why | fixture design |
| `neuro_period` | 7 days of synthetic DD activity with a 24.5 h period plus noise | `24.5` h (± 0.25) | generator parameter |
| `neuro_distance` | DLC fixture: a point moving 10 px per frame in a straight line for 100 frames, px_per_cm 10, all likelihood 1.0 | `99` cm (99 steps × 1 cm) | hand calculation |
| `neuro_low_likelihood` | same path at `fps=5`, with frames 40–49 at likelihood 0.2 (a 2.2 s gap, so not bridged) | `88` cm (39 + 49 steps); the answer mentions 10 dropped frames | hand calculation |

## Tests (`tests/test_pack_neuro.py`, offline)

- Every bench row above holds at the unit level: the tool's output equals the hand count.
- Sleep:
  - a run of exactly `min_inactivity_minutes` counts; one minute shorter doesn't
  - a bout crossing lights-off is split between day and night correctly; document the rule
  - a bout crossing midnight belongs to the ZT day it started in; document the rule
- Irregular bins are refused with the row where they break.
- An empty channel and a dead channel are each excluded with the reason.
- The chi-square periodogram finds a pure 24 h sine. It finds no significant peak in white
  noise at α = 0.01, in at least 95 of 100 seeded runs; keep the run fast.
- DLC header detection works. An unknown bodypart lists the real ones. The gap rule stops
  distance across a gap longer than 1 s.

## Out of scope

Electrophysiology and imaging (spike sorting, calcium imaging). Those are their own projects,
for a lab that asks. Also out: video processing (we read DLC's output, not video), arousal
threshold experiments, and multibeam (DAM5M/DAM5H) files. Add those only if the lab uses them.
