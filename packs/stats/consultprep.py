"""
Consult prep — a one-page Markdown brief a researcher brings to a statistical consultant.

A fixed, plain template. The model fills the arguments from the conversation; the tool never
invents a field — an empty argument renders as "_(not given)_". With `data_file`, a short
profile of the file goes in, identifiers withheld (packs/_common/profile.py).
"""

from __future__ import annotations

from datetime import date

from packs._common import tables
from packs._common.profile import profile_frame, safe
from tools.toolspec import register_tool

NOT_GIVEN = "_(not given)_"


def _field(text: str) -> str:
    text = str(text or "").strip()
    return safe(text) if text else NOT_GIVEN


def _data_section(data_file: str) -> "tuple[str, object]":
    if not str(data_file or "").strip():
        return NOT_GIVEN, None
    df, path = tables.read_table(data_file)
    p = profile_frame(df)
    lines = [f"`{tables.shown_path(path)}`: {p['rows']} rows, {p['n_columns']} columns.", ""]
    for c in p["columns"]:
        kind = c.get("type", "")
        extra = c.get("summary", "")
        if not extra and "levels" in c:
            extra = f"{len(c['levels'])} levels"
        elif not extra and "mean" in c:
            extra = f"range {c['min']} – {c['max']}"
        lines.append(f"- `{c['name']}` — {kind}, {c['missing_pct']}% missing"
                     + (f"; {extra}" if extra else ""))
    if p.get("more_columns"):
        lines.append(f"- … and {len(p['more_columns'])} more columns")
    if p["problems"]:
        lines += ["", "Problems found:"] + [f"- {x}" for x in p["problems"][:8]]
    if p["identifier_columns"]:
        lines += ["", "Identifier-like columns (values withheld): "
                  + ", ".join(f"`{k}` ({v})" for k, v in p["identifier_columns"].items())]
    return "\n".join(lines), path


@register_tool("side_effecting")
def consult_prep(out_file: str, question: str, design: str = "", outcome: str = "",
                 predictors: str = "", data_file: str = "", tried: str = "",
                 constraints: str = "") -> dict:
    """Writes a one-page Markdown brief for a statistical consultant to out_file: research
    question, design, outcome and predictors, the data (a short profile of data_file with
    identifiers withheld, if given), what has been tried, constraints (deadline, software),
    and empty bullets for the user's questions. Fill each argument ONLY with what the user
    said; leave the rest empty — an empty field is written as "(not given)". Never overwrites
    data_file."""
    data_text, data_path = _data_section(data_file)
    target = tables.prepare_write(out_file, "consult_prep",
                                  inputs=(data_path,) if data_path else ())
    given = {k: bool(str(v or "").strip()) for k, v in
             {"question": question, "design": design, "outcome": outcome,
              "predictors": predictors, "data_file": data_file, "tried": tried,
              "constraints": constraints}.items()}
    body = "\n".join([
        "# Brief for a statistical consultation",
        "",
        f"_Prepared {date.today().isoformat()}. First-pass notes to start the conversation, "
        "not an analysis plan._",
        "",
        "## Research question", "", _field(question), "",
        "## Design", "", _field(design), "",
        "## Outcome and predictors", "",
        f"- **Outcome:** {_field(outcome)}",
        f"- **Predictors:** {_field(predictors)}", "",
        "## Data", "", data_text, "",
        "## What has been tried", "", _field(tried), "",
        "## Constraints", "", _field(constraints), "",
        "## Questions for the consultant", "", "- ", "- ", "- ", "",
    ])
    target.write_text(body, encoding="utf-8")
    tables.finish_write(target, "consult_prep")
    return {"file": tables.shown_path(target),
            "filled": [k for k, v in given.items() if v],
            "not_given": [k for k, v in given.items() if not v],
            "note": "Fields the user did not give are written as '(not given)'; the questions "
                    "section is left for the user to fill in."}
