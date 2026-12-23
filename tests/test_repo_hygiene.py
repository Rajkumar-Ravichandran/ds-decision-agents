"""Prevent accidental commit of Python bytecode under tests/."""

from __future__ import annotations

import subprocess
from pathlib import Path


def test_tests_pycache_not_tracked() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        ["git", "ls-files", "tests/__pycache__"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    tracked = [line for line in proc.stdout.splitlines() if line.strip()]
    assert tracked == [], tracked