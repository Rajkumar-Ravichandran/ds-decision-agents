"""Stable fingerprints for code and lockfiles used by experiment runs."""

from __future__ import annotations

import hashlib
from pathlib import Path


def source_fingerprint(project_root: str | Path | None = None) -> str:
    """Return a SHA-256 fingerprint of local agent code and dependency lockfiles.

    The hash uses working-tree contents, so it stays stable when unchanged code moves
    from an uncommitted state to a commit. It includes the adjacent editable core package
    when that checkout exists.
    """
    root = (
        Path(project_root).resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    package_dir = root / "src" / "dsal"
    if not package_dir.is_dir():
        package_dir = Path(__file__).resolve().parent

    files: list[tuple[str, Path]] = [
        (path.relative_to(root).as_posix(), path)
        for path in package_dir.rglob("*.py")
        if "__pycache__" not in path.parts
    ]
    for name in ("pyproject.toml", "uv.lock"):
        path = root / name
        if path.is_file():
            files.append((name, path))

    core_root = root.parent / "ds-agent-core"
    core_package = core_root / "src" / "dsal"
    if core_package.is_dir():
        files.extend(
            (f"ds-agent-core/{path.relative_to(core_root).as_posix()}", path)
            for path in core_package.rglob("*.py")
            if "__pycache__" not in path.parts
        )
        for name in ("pyproject.toml", "uv.lock"):
            path = core_root / name
            if path.is_file():
                files.append((f"ds-agent-core/{name}", path))

    digest = hashlib.sha256()
    for relative_name, path in sorted(files):
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
