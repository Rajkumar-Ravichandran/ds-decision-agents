"""Safe paths for decision-agent run artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path, PureWindowsPath
from typing import Any

RUN_FILES = ("config.json", "events.jsonl", "results.jsonl", "summary.json")
RUN_MANIFEST_FILE = "manifest.json"
_SEED_ERROR = "seeds must be a non-empty iterable of unique non-negative integers"


def validate_seeds(seeds: Iterable[int]) -> list[int]:
    """Require distinct non-negative integer seeds for repeatable model evaluations."""
    try:
        values = list(seeds)
    except TypeError:
        raise ValueError(_SEED_ERROR) from None
    if (
        not values
        or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in values)
        or len(values) != len(set(values))
    ):
        raise ValueError(_SEED_ERROR)
    return values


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
    if filename not in (*RUN_FILES, RUN_MANIFEST_FILE):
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


def validate_resume_config(
    config_path: str | Path,
    event_path: str | Path,
    results_path: str | Path,
    config: dict[str, Any],
) -> None:
    """Reject resume when existing trace or result rows belong to another configuration."""
    has_prior_artifacts = any(
        path.exists() and path.stat().st_size > 0 for path in (Path(event_path), Path(results_path))
    )
    if not has_prior_artifacts:
        return
    try:
        previous = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("existing run artifacts have no valid config; use a new run name") from exc
    if previous != config:
        raise ValueError("run configuration differs from existing artifacts; use a new run name")
