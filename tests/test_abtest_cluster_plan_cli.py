from __future__ import annotations

import json

from typer.testing import CliRunner

from dsal import decide_cli


def test_cluster_plan_cli_returns_power_plan_as_json() -> None:
    result = CliRunner().invoke(
        decide_cli.app,
        [
            "abtest-cluster-plan",
            "--baseline-mean",
            "50",
            "--sd",
            "10",
            "--mde-relative",
            "0.10",
            "--cluster-size",
            "12",
            "--icc",
            "0.10",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["analysis_unit"] == "cluster"
    assert report["clusters_per_arm"] >= 2
    assert report["target_power"] == 0.8
    assert report["achieved_power"] >= report["target_power"]


def test_cluster_plan_cli_rejects_invalid_icc() -> None:
    result = CliRunner().invoke(
        decide_cli.app,
        [
            "abtest-cluster-plan",
            "--baseline-mean",
            "50",
            "--sd",
            "10",
            "--mde-relative",
            "0.10",
            "--cluster-size",
            "12",
            "--icc",
            "1.1",
        ],
    )

    assert result.exit_code != 0
    assert "icc" in result.output
