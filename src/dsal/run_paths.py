"""Safe paths for decision-agent run artifacts."""

from __future__ import annotations

from pathlib import Path, PureWindowsPath

RUN_FILES = ("config.json", "events.jsonl", "results.jsonl", "summary.json")


def validate_run_name(name: str) -> str:
    """Require a run name to be one portable path component."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or PureWindowsPath(name).drive
    ):
        raise ValueError("run name must be a single directory name, without path components")
    return name


def run_directory(root: str | Path, name: str) -> Path:
    """Return a run directory only when it stays inside the configured runs folder."""
    name = validate_run_name(name)
    base = Path(root)
    target = base / name
    if target.is_symlink():
        raise ValueError(f"run directory must not be a symlink: {name!r}")
    try:
        target.resolve().relative_to(base.resolve())
    except ValueError as exc:
        raise ValueError(f"run directory is outside the configured runs folder: {name!r}") from exc
    return target


def run_file(directory: str | Path, filename: str) -> Path:
    """Return a run artifact path after rejecting symlinks and path escapes."""
    if filename not in RUN_FILES:
        raise ValueError(f"unsupported run artifact: {filename!r}")
    base = Path(directory)
    target = base / filename
    if target.is_symlink():
        raise ValueError(f"run artifact must not be a symlink: {filename!r}")
    try:
        target.resolve().relative_to(base.resolve())
    except ValueError as exc:
        raise ValueError(f"run artifact is outside its run directory: {filename!r}") from exc
    return target
