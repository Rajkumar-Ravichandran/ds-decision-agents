"""Causal abstain rows → TraceBench discover → ship gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "examples" / "abstain" / "case-rows-sketch.json"
SCRIPT = ROOT / "eval" / "compose_abstain_discover_stack.py"
TRACEBENCH = ROOT.parent / "TraceBench"


def test_compose_builds_portable_only(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--rows",
            str(ROWS),
            "--run-id",
            "local-ds-abstain",
            "--out-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads((tmp_path / "abstain-portable.json").read_text())
    assert payload["summary"]["false_successes"] == 1


@pytest.mark.skipif(not (TRACEBENCH / "src" / "tracebench").is_dir(), reason="TraceBench sibling")
def test_compose_sketch_import_and_hold_gate() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--rows",
                str(ROWS),
                "--run-id",
                "ds-compose-sketch",
                "--out-dir",
                str(tmp_path),
                "--tracebench-import",
            ],
            cwd=ROOT,
            env={**os.environ, "TRACEBENCH_ROOT": str(TRACEBENCH)},
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        discover = json.loads((tmp_path / "abstain-discover.json").read_text())
        assert discover["gate_status"] == "fail"
        receipt = json.loads((tmp_path / "ship-receipt.json").read_text())
        assert receipt["decision"] == "hold"