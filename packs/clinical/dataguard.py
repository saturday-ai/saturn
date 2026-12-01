"""
Data guard — is a folder approved for a class of data? The check is packs/clinical/locations.py
(shared with guard_hook.py, the before-write hook that enforces it on every write).
"""

from __future__ import annotations

from packs.clinical.locations import check
from tools.toolspec import register_tool


@register_tool("read_only")
def check_location(path: str, data_class: str = "phi") -> dict:
    """Whether a folder or file path is inside a folder the user's config approves for a data
    class: "phi" (identified), "limited" (a limited data set) or "deidentified". Symlinks and
    '..' are resolved first. Returns allowed, the approved folder that matched, and the rule.
    When nothing is configured for the class, nothing is approved — it says so."""
    return check(path, data_class)
