# `neuro` pack — activity, sleep and behavior data (2026-12-01)

For the Michigan Neuroscience Institute's member labs. Built from `MDS/05-neuro-pack.md` on
the pack seam. **Confirm what the Allada lab records before pitching `flysleep`**: it was
built against damr's reader and synthetic files, not a lab's own monitor files.

## Toolkits (off until `/tools on <key>`; `pip install 'saturn-agent[neuro]'`)

| Toolkit | Tools | Risk |
|---|---|---|
| `flysleep` | `read_dam`, `sleep_summary`, `sleep_table`, `periodogram` | read_only (+untrusted), read_only, side_effecting, read_only |
| `tracking` | `tracking_summary` | read_only |

- **`read_dam`** — monitor, first / last reading, bin length (irregular bins refused with the
  reading where they break), rows with a status other than 1, per channel total counts, empty,
  dead (no activity in the final 24 h; the time given). Never the count matrix.
- **`sleep_summary`** — sleep = a run of `min_inactivity_minutes` (5) or more with zero
  counts (Shaw et al. 2000; Hendricks et al. 2000). Per channel per ZT day: total, day,
  night sleep; day / night bouts and mean length; latency; activity per waking minute. Empty
  and dead channels excluded with the reason. Groups (`"wt:1-16;mut:17-32"`) give means.
  Bins longer than a minute need `min_inactivity_minutes` to be a multiple. Past 64
  channel-days, per-channel means only; `sleep_table` writes every day to a CSV.
- **`periodogram`** — chi-square (Sokolove & Bushell 1978) or Lomb–Scargle, 0.1 h steps,
  α = 0.01 corrected over the periods tested; the best period, `rhythmic`, relative power,
  three peaks.
- **`tracking_summary`** — a DLC CSV (scorer / bodyparts / coords rows): distance, mean and
  median speed, % immobile, % frames dropped (likelihood < `likelihood_min`, never
  interpolated; no distance across a gap over 1 s); ROI time and entries.

## As built

- **DAM layout** from Rethomics' damr (`R/aaa.R`, `R/read-dam-file.R`, read 2026-12-01):
  42 tab-separated columns — index, date (`%d %b %y`), time, status, six system columns
  (column 8 the data type on a DAM5; `TA` rows dropped), 32 channels. Only status 1 is a
  reading; any other is counted and treated as missing — never as zero, which would read as
  sleep. Duplicate timestamps keep the first row, as damr does. The TriKinetics notes PDF was
  unreachable: check one real file from the lab.
- **Bout rules** (in every result's `work`): a bout's minutes count in the ZT day and phase
  each falls in, so a bout across lights-off splits between day and night; the bout itself
  (count, length) belongs to the ZT day and phase it starts in, so a bout across clock
  midnight — or across ZT0 — belongs to the day it started. Latency is lights-off to the first
  bout starting at or after it, 0 if already asleep.
- **Chi-square periodogram is zeitgebr's computation** (`R/chi-sq-periodogram.R`): all N
  points folded by index mod P, Qp = Σ(Mh − M)²·N·(N/P) / Σ(Xi − M)², line χ²(P) at
  1 − (1 − α)^(1/m). A first version dropped the trailing partial cycle and peaked at 24.0 h
  for a 24.5 h rhythm (24.0 h divides 7 days exactly, so it kept more data); folding every
  point fixed it. zeitgebr's df P is kept for parity, where the paper has P − 1. On seeded
  white noise, 0 of 100 runs cross the line.
- **Lomb–Scargle**: scipy's power over the variance (≈ Exp(1) on noise); the line is where
  the false-alarm probability over the M periods equals α.
- Multi-animal DLC files (an `individuals` row) are refused in this version.
- `sleep_summary` and `tracking_summary` carry a one-line `summary` with units, for the model.

## Measured

_Pending: `--toolkit flysleep,tracking`, with and without `--on`, qwen3.5:4b, 3 runs a side._

## Out of scope

Electrophysiology and imaging, video processing, arousal-threshold experiments, multibeam
DAM5M/DAM5H files.
