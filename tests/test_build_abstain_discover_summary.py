"""Smoke for eval/build_abstain_discover_summary.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "eval" / "build_abstain_discover_summary.py"
ROWS = ROOT / "examples" / "abstain" / "case-rows-sketch.json"


def test_build_abstain_portable_summary(tmp_path: Path) -> None:
    out = tmp_path / "portable.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-id",
            "ds-abstain-sketch",
            "--rows",
            str(ROWS),
            "--out",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["summary"]["false_successes"] == 1