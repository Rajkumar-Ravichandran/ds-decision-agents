"""Seal and verify the integrity of completed local evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from dsal.artifacts import atomic_write_text
from dsal.run_paths import RUN_FILES, RUN_MANIFEST_FILE, run_file

_SCHEMA = "dsal.run-manifest/v1"
_REQUIRED_FILES = frozenset({"config.json", "results.jsonl", "summary.json"})
_SHA256 = re.compile(r"[a-f0-9]{64}\Z")
_MAX_MANIFEST_BYTES = 64 * 1024


def _run_directory(run_dir: str | Path) -> Path:
    path = Path(run_dir)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("run directory must be a real directory")
    return path.resolve(strict=True)


def _digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _present_run_files(run_dir: Path, *, require_complete: bool = True) -> list[Path]:
    files: list[Path] = []
    for name in RUN_FILES:
        path = run_file(run_dir, name)
        if path.exists():
            if not path.is_file():
                raise ValueError(f"run artifact must be a regular file: {name}")
            files.append(path)
    names = {path.name for path in files}
    missing = _REQUIRED_FILES - names
    if require_complete and missing:
        raise ValueError(f"run is missing required artifacts: {', '.join(sorted(missing))}")
    return files


def seal_run(run_dir: str | Path) -> dict[str, Any]:
    """Write a non-overwriting SHA-256 manifest for the standard run artifacts."""
    directory = _run_directory(run_dir)
    manifest_path = run_file(directory, RUN_MANIFEST_FILE)
    if manifest_path.exists():
        raise ValueError("run already has a manifest; remove it only after reviewing the change")

    artifacts = []
    for path in _present_run_files(directory):
        size, digest = _digest(path)
        artifacts.append({"name": path.name, "size_bytes": size, "sha256": digest})
    manifest = {"schema": _SCHEMA, "artifacts": artifacts}
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"status": "sealed", "manifest": RUN_MANIFEST_FILE, "artifact_count": len(artifacts)}


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    if path.is_symlink():
        raise ValueError("run manifest must not be a symlink")
    if not path.is_file():
        raise ValueError("run manifest does not exist")
    if path.stat().st_size > _MAX_MANIFEST_BYTES:
        raise ValueError("run manifest exceeds 64 KiB")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("run manifest is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict) or set(value) != {"schema", "artifacts"}:
        raise ValueError("run manifest has an invalid shape")
    if value["schema"] != _SCHEMA:
        raise ValueError("run manifest schema is not supported")
    artifacts = value["artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("run manifest artifacts must be a non-empty array")

    seen: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict) or set(artifact) != {"name", "size_bytes", "sha256"}:
            raise ValueError("run manifest contains an invalid artifact entry")
        name = artifact["name"]
        if not isinstance(name, str) or name not in RUN_FILES or name in seen:
            raise ValueError("run manifest contains an unsupported or duplicate artifact name")
        if type(artifact["size_bytes"]) is not int or artifact["size_bytes"] < 0:
            raise ValueError(f"run manifest has an invalid size for {name}")
        if not isinstance(artifact["sha256"], str) or not _SHA256.fullmatch(artifact["sha256"]):
            raise ValueError(f"run manifest has an invalid SHA-256 digest for {name}")
        seen.add(name)
    if not _REQUIRED_FILES <= seen:
        raise ValueError("run manifest does not cover all required run artifacts")
    return artifacts


def verify_run(run_dir: str | Path) -> dict[str, Any]:
    """Check that sealed standard artifacts still match their manifest."""
    directory = _run_directory(run_dir)
    manifest_path = run_file(directory, RUN_MANIFEST_FILE)
    artifacts = _load_manifest(manifest_path)
    recorded = {artifact["name"]: artifact for artifact in artifacts}
    issues: list[dict[str, str]] = []

    for path in _present_run_files(directory, require_complete=False):
        expected = recorded.get(path.name)
        if expected is None:
            issues.append({"file": path.name, "reason": "not_in_manifest"})
            continue
        size, digest = _digest(path)
        if size != expected["size_bytes"]:
            issues.append({"file": path.name, "reason": "size_mismatch"})
        elif digest != expected["sha256"]:
            issues.append({"file": path.name, "reason": "digest_mismatch"})

    present = {path.name for path in _present_run_files(directory, require_complete=False)}
    for name in recorded.keys() - present:
        issues.append({"file": name, "reason": "missing_file"})
    return {
        "status": "pass" if not issues else "fail",
        "files_checked": len(artifacts),
        "issues": sorted(issues, key=lambda issue: (issue["file"], issue["reason"])),
    }
