# `survey` pack — coding open-ended responses, and redacting them (2026-12-01)

For AI@ISR, ISR's applied AI group. Built from `MDS/01-survey-pack.md` on the pack seam.
Synthetic responses only.

## Why

AI@ISR runs its own transcription and redaction; this pack builds the researcher-side work
around it and makes "redacted first" a rule the tools enforce. The core job is qualitative
coding: a small model proposes codes well enough, but invents codes, paraphrases quotes and
loses track of rows. So the model proposes, and the tools verify and record.

## Toolkits (off until `/tools on <key>`; `pip install 'saturn-agent[survey]'`)

| Toolkit | Tools | Risk |
|---|---|---|
| `codebook` | `load_codebook`, `record_codes`, `agreement`, `code_frequencies` | read_only (+untrusted), side_effecting, read_only, read_only |
| `redact` | `scan_identifiers`, `redact_file` | read_only, side_effecting |

- **`load_codebook`** — CSV, XLSX or a Markdown table; `code`, `label`, `definition`,
  optional `include`, `exclude`, `parent`. Problems: duplicates, empty definitions, unknown
  parents, codes differing only by case or spaces. No `code` column → refused, naming the
  columns found.
- **`record_codes`** — every assignment checked before anything is written: the id exists,
  each code is in the codebook (else "closest: …"), the quote is a substring of the response
  after only whitespace and curly-quote normalising, confidence is high / medium / low.
  Rejected entries come back with the reason; valid ones are written (`id, codes, quote,
  confidence, coder, coded_at, needs_review`), replacing an earlier row for the same id and
  coder; `progress` is coded / total for the coder. `needs_review` for low confidence or no
  code. **Redacted first**: with `packs.survey.require_redacted` (default true), text that
  still holds identifiers is refused, naming categories and row counts, never values.
- **`agreement`** — per code: the 2×2, percent agreement, Cohen's κ with the po / pe / κ
  arithmetic; mean κ and the codes under 0.6; ids in only one file counted.
- **`code_frequencies`** — counts and % per code, `(no code)` included; a crosstab by a
  responses-file column with the counts behind every percentage.
- **`scan_identifiers`** / **`redact_file`** — identifiers by category with masked first-5
  locations; a redacted copy with `[CATEGORY]` tags and `<stem>.redaction-report.md`
  (counts by category and column, rows changed, settings, timestamp). Never over the source.

## As built

- **Two response fixtures**, where the spec has one: the redacted-first gate refuses a file
  with identifiers, so coding tasks read `bench_survey_responses.csv` and identifier tasks
  `bench_survey_raw.csv`.
- **`code_frequencies(coded_file, responses_file, by, id_column, codes_column)`** — the
  spec's `by` and `by_column` are one argument, `by`, a column of `responses_file`.
- A name-like column is withheld whole (`[NAME]`); a role header that holds a person
  (interviewer, clinician, …) counts as a name column.
- `agreement` refuses a file with an id on more than one row (several coders in one file)
  rather than guess which row to use.
- **Before `redact_file` is pitched**, ask Alexis whether AI@ISR would share its category
  scheme; if they would rather researchers use their own service, ship only
  `scan_identifiers` and the gate.
- `survey_kappa`'s Fact accepts "0.4", which a wrong 0.45 would also match — the number-safe
  matcher lets a decimal run on.

## Measured

_Pending: `--toolkit codebook,redact`, with and without `--on`, qwen3.5:4b, 3 runs a side._

## Out of scope

Transcription, NER for names, theme discovery without a codebook, summarising transcripts
(next, once coding is trusted, on redacted input only).
