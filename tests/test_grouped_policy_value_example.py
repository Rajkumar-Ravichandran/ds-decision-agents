from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_grouped_policy_value_example_runs_and_reports_known_group_lifts() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, str(root / "examples" / "grouped_policy_value_demo.py")],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    report = json.loads(completed.stdout)
    groups = {row["group_value"]: row for row in report["groups"]}

    assert set(groups) == {"north", "south"}
    assert groups["north"]["n"] == groups["south"]["n"] == 2500
    assert groups["north"]["improvement_vs_treat_none"]["estimate"] == pytest.approx(
        1.0, abs=0.2
    )
    assert groups["south"]["improvement_vs_treat_none"]["estimate"] == pytest.approx(
        2.5, abs=0.25
    )
    assert "not adjusted for multiple comparisons" in report["inference_note"]
