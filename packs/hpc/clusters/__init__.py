"""The cluster profiles (`<name>.yaml` beside this file) and their loader.

Each value is {value, source}; `source` names an entry of the profile's `sources`. A profile
checked more than STALE_DAYS ago makes every tool that reads it add a note."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

from tools.toolspec import ToolError

STALE_DAYS = 180
_DIR = Path(__file__).resolve().parent


def names() -> "list[str]":
    return sorted(p.stem for p in _DIR.glob("*.yaml"))


def today() -> date:
    """The seam tests freeze."""
    return date.today()


def load(name: str) -> dict:
    key = str(name or "").strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    path = _DIR / f"{key}.yaml"
    if not path.is_file():
        raise ToolError(f"no cluster profile {name!r}; the profiles are: {', '.join(names())}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def value(entry, default=None):
    return entry.get("value", default) if isinstance(entry, dict) else default


def source(profile: dict, entry) -> str:
    """The URL behind a {value, source} entry."""
    if not isinstance(entry, dict):
        return ""
    return str(profile.get("sources", {}).get(entry.get("source"), entry.get("source", "")))


def stale_note(profile: dict) -> "str | None":
    checked = profile.get("checked")
    if isinstance(checked, str):
        checked = date.fromisoformat(checked)
    if checked is None or (today() - checked).days > STALE_DAYS:
        return (f"profile last checked {checked}: the {profile.get('name')} limits may have "
                f"changed — check {', '.join(profile.get('sources', {}).values())}")
    return None
