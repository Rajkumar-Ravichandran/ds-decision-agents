"""Discover audit → ship/hold receipt."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from dsal.relai_discover_ship_receipt import grade_relai_discover_for_ship

ROOT = Path(__file__).resolve().parents[1]
TRACEBENCH = ROOT.parent / "TraceBench"
KGA_ROWS = ROOT.parent / "knowledge_graph_data_agent" / "examples" / "skillevaluator" / "discover-rows-sketch.json"


def test_skillevaluator_fail_audit_holds() -> None:
    audit = {
        "producer": "tracebench.skillevaluator-discover-import",
        "gate_status": "fail",
        "findings": [{"id": "x", "confidence": "high"}],
    }
    receipt = grade_relai_discover_for_ship(audit)
    assert receipt.decision == "hold"
    assert not receipt.passed


def test_autofa_audit_with_findings_review() -> None:
    audit = {
        "producer": "tracebench.autofa-discover-import",
        "gate_status": "unknown",
        "findings": [{"id": "y", "confidence": "medium"}],
    }
    receipt = grade_relai_discover_for_ship(audit)
    assert receipt.decision == "abstain_review"


@pytest.mark.skipif(not (TRACEBENCH / "src" / "tracebench").is_dir(), reason="TraceBench")
@pytest.mark.skipif(not KGA_ROWS.is_file(), reason="KGA sketch rows")
def test_end_to_end_sketch_import_to_ship_receipt() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        portable = tmp_path / "portable.json"
        discover = tmp_path / "discover.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(TRACEBENCH / "src")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT.parent / "knowledge_graph_data_agent" / "eval" / "build_skillevaluator_discover_summary.py"),
                "--run-id",
                "dsal-sketch",
                "--rows",
                str(KGA_ROWS),
                "--out",
                str(portable),
            ],
            cwd=ROOT.parent / "knowledge_graph_data_agent",
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        proc2 = subprocess.run(
            [
                sys.executable,
                "-m",
                "tracebench",
                "skillevaluator-discover-import",
                str(portable),
                "--json-out",
                str(discover),
            ],
            cwd=TRACEBENCH,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc2.returncode == 0, proc2.stderr
        audit = json.loads(discover.read_text(encoding="utf-8"))
        receipt = grade_relai_discover_for_ship(audit)
        assert receipt.decision == "hold"