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


def _run(rows: Path, out: Path, run_id: str = "run-1") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--run-id", run_id, "--rows", str(rows), "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    payload = json.loads(ROWS.read_text(encoding="utf-8"))
    payload["case_results"].append(dict(payload["case_results"][0]))
    source = tmp_path / "duplicate.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    result = _run(source, tmp_path / "out.json")

    assert result.returncode == 1
    assert "duplicate case_id" in result.stderr


def test_rejects_blank_run_id(tmp_path: Path) -> None:
    result = _run(ROWS, tmp_path / "out.json", run_id="  ")

    assert result.returncode == 1
    assert "run_id must be a non-empty string" in result.stderr


def test_refuses_to_overwrite_input_rows(tmp_path: Path) -> None:
    source = tmp_path / "rows.json"
    source.write_text(ROWS.read_text(encoding="utf-8"), encoding="utf-8")

    result = _run(source, source)

    assert result.returncode == 1
    assert "must not overwrite the input" in result.stderr
    assert json.loads(source.read_text(encoding="utf-8"))["case_results"]
