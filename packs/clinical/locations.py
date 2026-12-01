"""
Locations — is a folder approved for a class of data? (The check behind check_location and
guard_hook; a plain module, so the hook can import it without the tool registry.)

The approved folders are the user's own config (packs.clinical.approved_dirs), filled in from
what their Data Office requires. Nothing configured approves nothing. Paths are compared after
`~`, `..` and symlinks are resolved (core/workspace.normalize), so a link inside an approved
folder that points outside it is outside it.

guard_hook.py turns the same check into a before-write hook (core/hooks: a non-zero exit
refuses the write).
"""

from __future__ import annotations

from pathlib import Path

from tools.toolspec import ToolError

CLASSES = ("phi", "limited", "deidentified")
_ALIASES = {"phi": "phi", "identified": "phi", "limited": "limited",
            "limited_data_set": "limited", "lds": "limited", "deidentified": "deidentified",
            "de-identified": "deidentified", "deid": "deidentified"}


def approved(data_class: str) -> "list[str]":
    from config import get_config

    dirs = get_config().get(f"packs.clinical.approved_dirs.{data_class}", []) or []
    return [str(d) for d in (dirs if isinstance(dirs, list) else [dirs]) if str(d).strip()]


def check(path: str, data_class: str = "phi") -> dict:
    from core import workspace

    cls = _ALIASES.get(str(data_class or "phi").strip().lower().replace(" ", "_"))
    if cls is None:
        raise ToolError(f"data_class must be one of {', '.join(CLASSES)}")
    if not str(path or "").strip():
        raise ToolError("path is empty: name the folder or file to check")
    try:
        target = workspace.normalize(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolError(f"cannot resolve {path}: {exc}") from None
    shown = workspace.display(target)
    dirs = approved(cls)
    if not dirs:
        return {"path": shown, "data_class": cls, "allowed": False,
                "rule": f"nothing is configured for {cls} data: no folder is approved",
                "how_to_configure": ("add the folders your Data Office approves to "
                                     f"packs.clinical.approved_dirs.{cls} in config.yaml")}
    for d in dirs:
        try:
            folder = Path(d).expanduser().resolve()
        except (OSError, RuntimeError):
            continue
        if workspace._inside(target, folder):
            return {"path": shown, "data_class": cls, "allowed": True,
                    "approved_folder": workspace.display(folder),
                    "rule": f"inside {workspace.display(folder)}, approved for {cls} data in "
                            f"packs.clinical.approved_dirs.{cls}"}
    return {"path": shown, "data_class": cls, "allowed": False,
            "approved_folders": [workspace.display(Path(d).expanduser()) for d in dirs],
            "rule": f"not inside any folder approved for {cls} data (links and '..' resolved)"}
