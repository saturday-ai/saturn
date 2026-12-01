"""
Codebook coding — the model proposes codes; these tools check them against the codebook and
the response text, record them, and measure agreement.
"""

from __future__ import annotations

import difflib
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from packs._common import identifiers, tables
from packs._common.profile import num, safe
from tools.toolspec import ToolError, register_tool

CONFIDENCE = ("high", "medium", "low")
OUT_COLUMNS = ["id", "codes", "quote", "confidence", "coder", "coded_at", "needs_review"]
_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "‚": "'",
                         " ": " "})


def _norm(text) -> str:
    """Whitespace collapsed and curly quotes straightened — the only normalising a quote gets
    before it must be found in the response."""
    return " ".join(str(text or "").translate(_QUOTES).split())


# ── the codebook ─────────────────────────────────────────────────────────────────────────────

def _markdown_table(path: Path) -> pd.DataFrame:
    rows = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip().startswith("|")]
    rows = [r for r in rows if not re.fullmatch(r"\|[\s:|-]+\|?", r)]
    if not rows:
        raise ToolError(f"{path.name} has no Markdown table (| code | label | definition |)")
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    head, body = cells[0], [c + [""] * (len(cells[0]) - len(c)) for c in cells[1:]]
    return pd.DataFrame([b[:len(head)] for b in body], columns=head)


def read_codebook(file_path: str) -> "tuple[list[dict], list[str], Path]":
    path = tables.resolve_input(file_path)
    if path.suffix.lower() in (".md", ".markdown"):
        df = _markdown_table(path)
    else:
        df, path = tables.read_table(file_path)
    cols = {c.strip().lower(): c for c in df.columns}
    if "code" not in cols:
        raise ToolError(f"{path.name} has no `code` column; its columns are "
                        f"{', '.join(df.columns)}. A codebook needs code, label and definition "
                        "(and optionally include, exclude, parent).")
    get = lambda row, k: " ".join(str(row[cols[k]]).split()) if k in cols else ""
    book, problems, seen, folded = [], [], {}, {}
    for _, row in df.iterrows():
        code = get(row, "code")
        if not code:
            continue
        entry = {k: get(row, k) for k in ("code", "label", "definition", "include", "exclude",
                                          "parent")}
        book.append({k: v for k, v in entry.items() if v or k in ("code", "label", "definition")})
        if code in seen:
            problems.append(f"duplicate code {code!r}")
        seen[code] = True
        key = code.casefold().replace(" ", "")
        if key in folded and folded[key] != code:
            problems.append(f"codes {folded[key]!r} and {code!r} differ only by case or spaces")
        folded.setdefault(key, code)
        if not entry["definition"]:
            problems.append(f"{code}: empty definition")
    codes = {b["code"] for b in book}
    for b in book:
        if b.get("parent") and b["parent"] not in codes:
            problems.append(f"{b['code']}: parent {b['parent']!r} is not a code")
    if not book:
        raise ToolError(f"{path.name} has a code column but no codes in it")
    return book, problems, path


@register_tool("read_only", untrusted=True)
def load_codebook(file_path: str) -> dict:
    """Reads a codebook — CSV, XLSX or a Markdown table — with columns code, label, definition
    and optionally include, exclude, parent. Returns the codebook and its problems (duplicate
    codes, empty definitions, a parent that is not a code, codes that differ only by case or
    spaces); a codebook with problems still loads. Read it before coding: only its codes may be
    used."""
    book, problems, path = read_codebook(file_path)
    return {"file": tables.shown_path(path), "codes": len(book), "codebook": book,
            "problems": problems}


# ── record_codes ─────────────────────────────────────────────────────────────────────────────

def _responses(file_path, id_column, text_column):
    df, path = tables.read_table(file_path)
    idc, txt = tables.column(df, id_column, "id_column"), tables.column(df, text_column,
                                                                         "text_column")
    ids = df[idc].astype(str).str.strip()
    dup = ids[ids.duplicated() & (ids != "")]
    if len(dup):
        raise ToolError(f"{idc} repeats {len(dup)} id(s) in {path.name}: each response needs "
                        "its own id")
    return dict(zip(ids, df[txt].astype(str))), path, idc, txt


def require_redacted() -> bool:
    from config import get_config

    return get_config().get("packs.survey.require_redacted", True) is not False


def _identifier_gate(texts: dict, column: str) -> None:
    cats, rows = {}, 0
    for text in texts.values():
        found = {h.category for h in identifiers.scan_text(text)}
        if found:
            rows += 1
            for c in found:
                cats[c] = cats.get(c, 0) + 1
    if cats:
        names = ", ".join(f"{c} ({n} row{'s' * (n != 1)})" for c, n in sorted(cats.items()))
        raise ToolError(f"the {column} column still holds identifiers — {names}, in {rows} "
                        "row(s) — and responses are coded only once redacted. Make a redacted "
                        "copy with redact_file (or your group's redaction service) and code "
                        "that. (packs.survey.require_redacted: false in config.yaml turns this "
                        "check off.)")


@register_tool("side_effecting")
def record_codes(responses_file: str, codebook_file: str, id_column: str, text_column: str,
                 assignments: "list[dict]", out_file: str, coder: str = "herth") -> dict:
    """Records codes for a batch of open-ended responses after checking every one.
    assignments: a list of {"id": ..., "codes": ["CODE", ...], "quote": "...",
    "confidence": "high" | "medium" | "low"} — one per response coded in this batch. Each is
    checked before anything is written: the id exists in responses_file, every code is in the
    codebook, the quote is copied EXACTLY from that response (only whitespace and curly quotes
    are forgiven), confidence is one of the three. Invalid entries are not written; they come
    back in `rejected` with the reason, to fix and resend. Valid ones are saved to out_file
    (CSV: id, codes, quote, confidence, coder, coded_at, needs_review), replacing an earlier row
    for the same id and coder. A response that fits no code: send codes [] — it is recorded for
    review. Refuses responses that still hold identifiers (redact them first)."""
    book, _problems, book_path = read_codebook(codebook_file)
    codes = [b["code"] for b in book]
    texts, resp_path, idc, txt = _responses(responses_file, id_column, text_column)
    if require_redacted():
        _identifier_gate(texts, txt)
    if not isinstance(assignments, list) or not assignments:
        raise ToolError("assignments is empty: send a list of {id, codes, quote, confidence}")
    target = tables.prepare_write(out_file, "record_codes", inputs=(resp_path, book_path))
    who = str(coder or "herth").strip() or "herth"
    stamp = datetime.now().isoformat(timespec="seconds")
    good, rejected = [], []
    for i, a in enumerate(assignments, start=1):
        if not isinstance(a, dict):
            rejected.append({"entry": i, "reason": "not an object {id, codes, quote, confidence}"})
            continue
        rid = str(a.get("id", "")).strip()
        given = a.get("codes") or []
        given = [given] if isinstance(given, str) else list(given)
        given = [str(c).strip() for c in given if str(c).strip()]
        quote = _norm(a.get("quote", ""))
        conf = str(a.get("confidence", "")).strip().lower()
        reasons = []
        if rid not in texts:
            reasons.append(f"id {rid!r} is not in {resp_path.name}")
        for c in given:
            if c not in codes:
                close = difflib.get_close_matches(c, codes, n=1, cutoff=0.5)
                reasons.append(f"code {c!r} is not in the codebook"
                               + (f" — closest: {close[0]}" if close else ""))
        if conf not in CONFIDENCE:
            reasons.append(f"confidence must be high, medium or low, not {conf or 'empty'!r}")
        if rid in texts:
            if given and not quote:
                reasons.append(f"no quote for response {rid}: copy the words that support the "
                               "code")
            elif quote and quote not in _norm(texts[rid]):
                reasons.append(f"quote not found in response {rid}: copy it exactly from the "
                               "response, don't paraphrase")
        if reasons:
            rejected.append({"id": rid, "reason": "; ".join(reasons)})
            continue
        good.append({"id": rid, "codes": ";".join(given), "quote": quote, "confidence": conf,
                     "coder": who, "coded_at": stamp,
                     "needs_review": conf == "low" or not given})
    if target.exists():
        old = pd.read_csv(target, dtype=str, keep_default_na=False)
        if list(old.columns) != OUT_COLUMNS:
            raise ToolError(f"{target.name} exists and is not a coding file ({', '.join(old.columns)}); "
                            "name a new out_file")
    else:
        old = pd.DataFrame(columns=OUT_COLUMNS)
    redone = {(g["id"], who) for g in good}
    keep = old[[(r, c) not in redone for r, c in zip(old["id"], old["coder"])]]
    new = pd.concat([keep, pd.DataFrame(good, columns=OUT_COLUMNS).astype(str)], ignore_index=True)
    if good:
        new.to_csv(target, index=False)
        tables.finish_write(target, "record_codes")
    mine = set(new.loc[new["coder"] == who, "id"]) & set(texts)
    out = {"file": tables.shown_path(target), "written": len(good),
           "replaced": len(old) - len(keep), "rejected": rejected,
           "needs_review": [g["id"] for g in good if g["needs_review"] in (True, "True")],
           "progress": f"{len(mine)} of {len(texts)} responses coded by {who}"}
    if rejected:
        out["next"] = "fix the rejected entries and send only those again"
    return out


# ── agreement ────────────────────────────────────────────────────────────────────────────────

def _coded(file_path, id_column, codes_column) -> "tuple[dict, str]":
    df, path = tables.read_table(file_path)
    idc, cc = tables.column(df, id_column, "id_column"), tables.column(df, codes_column,
                                                                        "codes_column")
    ids = df[idc].astype(str).str.strip()
    if ids.duplicated().any():
        raise ToolError(f"{path.name} has {int(ids.duplicated().sum())} id(s) on more than one "
                        "row — several coders in one file? Split it so each file is one coder.")
    sets = {i: {c.strip() for c in re.split(r"[;,]", str(v)) if c.strip()}
            for i, v in zip(ids, df[cc])}
    return sets, tables.shown_path(path)


def kappa(a: int, b: int, c: int, d: int) -> dict:
    """Cohen's kappa for one code from its 2x2: a both yes, b A only, c B only, d both no."""
    n = a + b + c + d
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    k = None if pe == 1 else (po - pe) / (1 - pe)
    return {"both_yes": a, "a_only": b, "b_only": c, "both_no": d,
            "percent_agreement": num(100 * po, 4), "kappa": None if k is None else num(k, 4),
            "work": (f"po = (both yes + both no) / n = ({a} + {d}) / {n} = {num(po, 4)}; "
                     f"pe = (A yes·B yes + A no·B no) / n² = ({a + b}·{a + c} + {c + d}·{b + d}) "
                     f"/ {n}² = {num(pe, 4)}; "
                     + (f"κ = (po − pe) / (1 − pe) = {num(k, 4)}" if k is not None else
                        "κ undefined: both coders gave every response the same value"))}


@register_tool("read_only")
def agreement(file_a: str, file_b: str, id_column: str = "id", codes_column: str = "codes") -> dict:
    """Inter-coder agreement between two coding files (a person and Saturn, or two people), on
    the ids in both: per code, percent agreement and Cohen's kappa (treating "has this code" as
    yes/no), with the 2x2 counts and the po, pe and kappa arithmetic; overall, the mean kappa and
    the codes with kappa below 0.6. Ids in only one file are counted, never silently dropped.
    codes_column holds codes separated by ';'."""
    sa, fa = _coded(file_a, id_column, codes_column)
    sb, fb = _coded(file_b, id_column, codes_column)
    both = sorted(set(sa) & set(sb))
    if not both:
        raise ToolError("the two files share no ids: check id_column")
    codes = sorted(set().union(*(sa[i] for i in both), *(sb[i] for i in both)))
    per = {}
    for code in codes:
        x = [(code in sa[i], code in sb[i]) for i in both]
        per[code] = kappa(sum(p and q for p, q in x), sum(p and not q for p, q in x),
                          sum(q and not p for p, q in x), sum(not p and not q for p, q in x))
    ks = [v["kappa"] for v in per.values() if v["kappa"] is not None]
    return {"file_a": fa, "file_b": fb, "ids_compared": len(both),
            "only_in_a": len(set(sa) - set(sb)), "only_in_b": len(set(sb) - set(sa)),
            "per_code": per, "mean_kappa": num(sum(ks) / len(ks), 4) if ks else None,
            "low_agreement": [c for c, v in per.items() if v["kappa"] is not None and
                              v["kappa"] < 0.6],
            "note": "κ below 0.6 is commonly read as moderate or worse; a convention, not a rule."}


# ── code_frequencies ─────────────────────────────────────────────────────────────────────────

@register_tool("read_only")
def code_frequencies(coded_file: str, responses_file: str = "", by: str = "",
                     id_column: str = "id", codes_column: str = "codes") -> dict:
    """How many responses got each code, with the % of coded responses, from a coding file.
    With responses_file and by (a column of it, such as cohort or wave), a crosstab: per group,
    the responses and each code's count and %, joined on id_column. Every percentage comes with
    the counts behind it."""
    sets, shown = _coded(coded_file, id_column, codes_column)
    n = len(sets)
    if not n:
        raise ToolError(f"{shown} has no coded responses")
    counts = {}
    for cs in sets.values():
        for c in cs or {"(no code)"}:
            counts[c] = counts.get(c, 0) + 1
    out = {"file": shown, "responses": n,
           "codes": {c: {"count": k, "pct": num(100 * k / n, 3)}
                     for c, k in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))},
           "note": "a response can have several codes, so the percentages can sum past 100"}
    if str(by or "").strip():
        if not str(responses_file or "").strip():
            raise ToolError("`by` is a column of responses_file: give responses_file too")
        df, _ = tables.read_table(responses_file)
        idc, bc = tables.column(df, id_column, "id_column"), tables.column(df, by, "by")
        group = dict(zip(df[idc].astype(str).str.strip(), df[bc].astype(str).str.strip()))
        table, missing = {}, 0
        for rid, cs in sets.items():
            g = group.get(rid)
            if g is None:
                missing += 1
                continue
            t = table.setdefault(safe(g) or "(blank)", {"responses": 0, "codes": {}})
            t["responses"] += 1
            for c in cs or {"(no code)"}:
                t["codes"][c] = t["codes"].get(c, 0) + 1
        for t in table.values():
            t["codes"] = {c: {"count": k, "pct": num(100 * k / t["responses"], 3)}
                          for c, k in sorted(t["codes"].items())}
        out["by"] = bc
        out["crosstab"] = table
        if missing:
            out["not_in_responses"] = missing
    return out
