# Herth packs for the December 2026 outreach: index and shared rules

Five pack specs, one per group Aadit emailed on 2026-12-01. Each is written for Claude Code
to implement inside the saturn repo (`github.com/saturday-ai/saturn`), on the same seam as
the existing `packs/biochem` pack.

| File | Pack | For | Toolkits |
|---|---|---|---|
| `01-survey-pack.md` | `survey` | AI@ISR (Alexis Castellanos) | `codebook`, `redact` |
| `02-stats-pack.md` | `stats` | CSCAR@ISR (Brady West) | `datasets`, `stats`, `power`, `consultprep` |
| `03-clinical-pack.md` | `clinical` | DOCTR (Data Office) | `extract`, `phiscan`, `dataguard` |
| `04-hpc-pack.md` | `hpc` | ARC / Armis2 | `slurm`, `modelfit` |
| `05-neuro-pack.md` | `neuro` | MNI (Ravi Allada) | `flysleep`, `tracking` |

## Suggested build order

1. **`_common/identifiers.py`** (below). `survey`, `stats` and `clinical` all use it.
2. **`stats`**. It needs no outside data, it's the most reusable pack, and it serves the
   people CSCAR@ISR sends our way.
3. **`hpc`**. It's small, and it's what ARC will ask about first.
4. **`clinical`**, then **`survey`**. Both should wait until we have a real (de-identified or
   synthetic) sample file from the group. Building against an invented schema wastes time.
5. **`neuro`**. Build it once MNI names a lab. The `flysleep` toolkit is aimed at the Allada
   lab's fly sleep work. Confirm that's what they actually run before building it.

## Before writing code (every pack)

Read, in this order:

1. `CLAUDE.md`, especially "Packs", "Tools" and "Trust stack".
2. `docs/superpowers/specs/2026-10-29-packs-design.md`.
3. `packs/__init__.py`, `packs/biochem/__init__.py`, `packs/biochem/labmath.py`,
   `packs/biochem/bench.py`. **These are the model. Copy their shape.**
4. `tests/test_packs.py`.
5. `tools/files.py` (`_resolve`, `_check_write_allowed`, `read_file`, `write_file`) and
   `stores/snapshots.py` (`snapshot_file`), for any tool that reads or writes a user file.

Work on branch `v2` (per `CLAUDE.md`). Commit messages follow `area: what changed` in lowercase,
e.g. `packs: stats pack with compare_groups`.

## Rules every pack follows

These rules come from how `biochem` and base Saturn already work. Don't relax them.

1. **The seam only.** A pack is `packs/<name>/__init__.py` (`TOOLKITS`, `MODULES`), its tool
   modules, an optional `bench.py`, and one extra in `pyproject.toml`. Add the pack's name to
   `packs.PACKS`. Add the extra to `dev` so CI tests it. The only base edits allowed are the
   ones a spec names explicitly under "Base edits". Each gets its own commit and test.
2. **Off by default.** Every pack toolkit is off until `/tools on <key>`. With every pack off,
   the prompt and the bound tools stay byte for byte the same as base Saturn.
   `test_the_base_prompt_does_not_move_while_the_pack_is_off` already covers this. Add the new
   pack to it.
3. **Compute, never recall.** These tools exist because a small local model gets the
   arithmetic, the units and the statistics wrong. Every number comes from code.
4. **Show the work.** Every result carries the method, the inputs it used and a `work` or
   `code` field. With these, the user can check the answer or rerun it outside Saturn.
5. **Refuse rather than guess.** A file that can't be parsed, a column that doesn't exist, a
   test whose assumptions fail badly: raise `toolspec.ToolError` with a message written for
   the model, saying what to give instead. A search that worked and found nothing returns
   `toolspec.NothingFound`.
6. **Risk tiers.**
   - A tool that only reads or computes is `read_only`.
   - A tool that returns a user file's content is `read_only, untrusted=True`, so the
     quarantine scans its output.
   - A tool that writes a file is `side_effecting` and follows `write_file`: `_resolve`, then
     `_check_write_allowed`, then `snapshot_file` before writing, so `/undo` works.
   - Never overwrite the input file. Refuse when `out_file` resolves to the same path.
   - No pack tool runs a subprocess or touches the network. `tests/test_no_new_egress.py`
     must keep passing untouched.
7. **Never echo identifiers.** Tool output goes into the model's context, and
   `stores/trace.py` records every model call's input in `database/db.sqlite`. So a tool that
   prints a patient's name or phone number writes it into the trace database.
   - Any tool reading research data uses `_common/identifiers.py` to find likely-identifier
     columns and values.
   - It reports them by category, location and count, with values masked (`J*** S****`,
     `***-***-1234`), never in full.
   - Profiles and data dictionaries omit example values for flagged columns.
8. **Honest limits.** A tool that finds identifiers must say in every result that pattern
   matching doesn't guarantee de-identification and that a person must review the output.
   No tool claims HIPAA compliance.
9. **One prompt line per toolkit**, like `labmath`'s. It names the tools and says the numbers
   come from them, never from the model's own arithmetic.

## Shared module: `packs/_common/identifiers.py`

This is not a pack, so don't add it to `PACKS`. It's a plain module that pack tool modules
import. It needs no third-party dependencies (stdlib `re` only).

```python
CATEGORIES = ("name", "email", "phone", "ssn", "date", "zip", "address", "mrn",
              "account", "url", "ip", "id_number")

def scan_text(text: str, *, roster: "set[str] | None" = None,
              extra_patterns: "dict[str, str] | None" = None) -> list[Hit]:
    """Every identifier-like span in text. Hit = (category, start, end, masked)."""

def flag_columns(columns: list[str], sample: "list[list[str]]") -> dict[str, str]:
    """column -> category for columns that look like identifiers, by header
    (name, first/last name, dob, birth, mrn, ssn, phone, email, address, zip, …)
    or by >= 50% of sampled non-empty cells matching one category."""

def mask(value: str, category: str) -> str:
    """'Jane Smith' -> 'J*** S****'; '734-555-1234' -> '***-***-1234';
    'jane@umich.edu' -> 'j***@umich.edu'; a date -> 'YYYY-**-**' (year kept)."""
```

- **Patterns.** Email, U.S. phone (with or without the country code, in any of the usual
  formats), SSN-shaped (`\d{3}-\d{2}-\d{4}`), dates finer than a year (ISO, `m/d/yyyy`,
  `Month d, yyyy`), 5- and 9-digit ZIP, URL, IPv4.
- **MRN and account numbers** have no universal shape. They come only from `extra_patterns`,
  which a pack's config supplies.
- **Names** can't be found reliably by regex. They come from (a) a `roster` the user supplies,
  for example a participant list file, and (b) columns flagged by header. Don't add an NER
  model in this version. Say so in the docstring.
- **Tests (`tests/test_identifiers.py`).** Every category is found in a positive example. None
  is found in a near-miss: a version number like `1.2.3`, a lab value like `7.4`, a 4-digit
  year alone. Masking never returns the full value. Header flagging works.

## Base edit shared by all packs: pack fixtures in the loop benchmark

Today `bench/planted.FIXTURES` is a base dict, so a pack task can't plant its own data file.
Add the smallest seam:

- In `packs/__init__.py`: `bench_fixtures() -> dict[str, str | bytes]` merges every loaded
  pack's optional `bench.FIXTURES`. A name clash raises.
- In `bench/worlds.py`: the workspace world plants `FIXTURES | packs.bench_fixtures()`.
- Test: a pack fixture is planted and removed with the others, and a clash raises.

Do this once, in its own commit (`bench: plant pack fixtures`), before the first pack that
needs it.

## Benchmark expectations (from the biochem caveat)

The biochem spec warns that its expected values came from its own tool, "so a wrong tool
passes its own task." Don't repeat that.

- Every `Fact` value in a pack's `bench.py` comes from an independent source: a textbook
  example, a published table, R's output, or a hand calculation.
- Put the source in a comment on the task.
- Every `Fact` also accepts `calculate` (or base tools) via `via=`, so the pack-off baseline
  is graded on its answer, exactly like `biochem`.

Measure each pack like `biochem` was measured:

```
python benchmark.py --loop --toolkit <key>
python benchmark.py --loop --toolkit <key> --on <key>
python benchmark.py --compare A.json B.json
```

Do this on the 4b (`qwen3.5:4b`) with 3 runs a side, then record the table in the pack's
design doc under "Measured".

## Deliverables per pack

- `packs/<name>/` (`__init__.py`, tool modules, `bench.py`), the extra in `pyproject.toml`,
  the name in `PACKS`.
- `tests/test_pack_<name>.py`, fully offline, following `tests/test_packs.py`.
- `docs/superpowers/specs/<date>-<name>-pack-design.md`, copied from the spec here and
  trimmed to what was built, with an "As built" section.
- The `CHANGELOG.md` `## [Unreleased]` entry and the one-paragraph mention in `CLAUDE.md`'s
  "Packs" section.
- `python -m pytest tests/ -q` passes in full.
