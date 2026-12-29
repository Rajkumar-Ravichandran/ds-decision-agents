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
            "--participant-retention",
            "0.85",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["analysis_unit"] == "cluster"
    assert report["clusters_per_arm"] >= 2
    assert report["target_power"] == 0.8
    assert report["achieved_power"] >= report["target_power"]
    assert report["participant_retention"] == 0.85
    assert report["enrollment_cluster_size"] == 15
    assert report["total_enrollment_individuals"] == (
        report["total_clusters"] * report["enrollment_cluster_size"]
    )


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


def test_cluster_sensitivity_cli_returns_the_requested_scenario_grid() -> None:
    result = CliRunner().invoke(
        decide_cli.app,
        [
            "abtest-cluster-sensitivity",
            "--baseline-mean",
            "50",
            "--sd",
            "10",
            "--mde-relative",
            "0.10",
            "--cluster-sizes",
            "8,12",
            "--iccs",
            "0.02,0.10",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["scenario_count"] == 4
    assert report["maximum_cluster_count_scenario"]["clusters_per_arm"] >= 2
    assert report["minimum_participant_count_scenario"]["total_individuals"] > 0


def test_cluster_sensitivity_cli_rejects_empty_values_and_bad_numbers() -> None:
    base = [
        "abtest-cluster-sensitivity",
        "--baseline-mean",
        "50",
        "--sd",
        "10",
        "--mde-relative",
        "0.10",
        "--cluster-sizes",
        "8,,12",
        "--iccs",
        "0.02,0.10",
    ]
    empty = CliRunner().invoke(decide_cli.app, base)
    bad_number = CliRunner().invoke(decide_cli.app, [*base[:8], "eight", *base[9:]])

    assert empty.exit_code != 0
    assert "comma-separated list" in empty.output
    assert bad_number.exit_code != 0
