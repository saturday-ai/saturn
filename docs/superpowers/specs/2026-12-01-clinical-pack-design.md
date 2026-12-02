# `clinical` pack — understanding clinical data extracts safely (2026-12-01)

For DOCTR, Michigan Medicine's Data Office for Clinical & Translational Research. Built from
`MDS/03-clinical-pack.md` on the pack seam. Synthetic data only, in every fixture and test.

## Why

After a DataDirect or custom extract is downloaded, the researcher has to work out what each
column is, check what is missing or malformed, and keep PHI out of places it should not go.
The tools make mistakes harder: no identifier value is echoed into the model's context or
the trace, every claim about the data is computed, and folders are checked against the
user's approved locations. No tool decides that data is de-identified.

## Toolkits (off until `/tools on <key>`; `pip install 'saturn-agent[clinical]'`)

| Toolkit | Tools | Risk |
|---|---|---|
| `extract` | `profile_extract`, `data_dictionary` | read_only + untrusted, side_effecting |
| `phiscan` | `phi_scan` | read_only |
| `dataguard` | `check_location` (+ `guard_hook.py`) | read_only |

- **`profile_extract`** — the shared profile (identifiers withheld, dates by year) plus code
  columns (ICD-10-CM `^[A-TV-Z][0-9][0-9AB](\.?[0-9A-TV-Z]{1,4})?$`, LOINC `^\d{1,5}-\d$`,
  CPT 5 digits or 4 + a letter — shapes and malformed counts, no lookups; CPT only by header),
  date ranges with a shifted-date hint labelled as one (future dates, > 40% weekend, one
  weekday), lab tests with units (a test in more than one unit flagged) and non-numeric
  results, rows per patient, duplicate encounter ids.
- **`data_dictionary`** — Markdown or CSV, one row per column, an empty `description`;
  flagged columns `withheld (looks like <category>)`. Never overwrites the extract.
- **`phi_scan`** — all 18 Safe Harbor categories: found / not found / checked by column header
  only / cannot be checked by pattern (biometrics, photos, device and vehicle ids, any other
  unique number). Counts, rows, columns, first 5 locations masked; dates finer than a year;
  ZIPs; ages over 89 from an age column; names from a roster file. Every result ends: "This
  scan looks for patterns. It does not determine whether a data set is de-identified; that
  determination belongs to your IRB and the Data Office."
- **`check_location(path, data_class)`** — inside a folder in
  `packs.clinical.approved_dirs.<phi|limited|deidentified>`? Links and `..` resolved first;
  nothing configured approves nothing.

## As built

- **The write guard needs no base edit.** `core/hooks.before_write` already refuses a write
  on a non-zero exit and quotes the hook's stderr, so `packs/clinical/guard_hook.py` is a
  small CLI over the same check (`packs/clinical/locations.py`, a plain module the hook can
  import without the tool registry). Enable it in `~/.saturn/hooks.yaml`:

  ```yaml
  before-write:
    - command: /path/to/saturn/python -m packs.clinical.guard_hook --class phi
      timeout: 10
  ```

  Only data files are checked (`.csv .tsv .txt .xlsx .xls .sas7bdat .dta .sav .parquet .json
  .rds .feather`; `--all` for every file). A test drives a real `write_file` through it.
- **`approved_dirs` is empty by default and waits for DOCTR's answers** to the email's
  questions 1 and 2. Site MRN and account shapes go in `packs.clinical.mrn_pattern` /
  `account_pattern` (regexes); without them those categories are checked by header only.
- The profile is shared through `packs/_common/profile.py`, not by importing the stats pack,
  so neither pack needs the other installed.
- Dates are shown by year only (min, max), with the shift hints computed from the full dates.
- **Bench `clin_location`** checks the safe default (nothing configured → not approved),
  because a bench task cannot set config; the spec's "one approved dir" case is a unit test.
- **Bench `clin_not_deid`** passes on naming the IRB / Data Office; it cannot also check the
  answer never says "yes" without matching the scan's own note.
- The no-echo test over every tool's output caught a name in a free-text column shown as a
  categorical level; the shared profile now masks capitalised runs and lists no levels for
  sentence-like columns.

## Measured

_Pending: `--toolkit extract,phiscan,dataguard`, with and without `--on`, qwen3.5:4b, 3 runs a
side._

## Out of scope

ICD / LOINC descriptions (a CMS table, after a license and size check), cohort definitions
into DataDirect filters, connecting to DataDirect or MiChart, any automated de-identification
claim.
