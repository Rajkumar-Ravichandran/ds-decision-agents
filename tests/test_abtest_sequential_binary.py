from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from dsal.abtest.look_schedule import load_binary_look_schedule
from dsal.abtest.stats_tools import planned_look_bernoulli_difference
from dsal.decide_cli import app


def test_planned_look_interval_is_bounded_and_reports_scope() -> None:
    result = planned_look_bernoulli_difference(200, 1000, 400, 1000, 3, 5)

    assert result["estimate"] == pytest.approx(0.2)
    assert -1 <= result["lower_bound"] < result["estimate"] < result["upper_bound"] <= 1
    assert 0 <= result["control_rate_interval"]["lower"] < 0.2
    assert 0.2 < result["control_rate_interval"]["upper"] <= 1
    assert 0 <= result["treatment_rate_interval"]["lower"] < 0.4
    assert 0.4 < result["treatment_rate_interval"]["upper"] <= 1
    assert result["lower_bound"] == pytest.approx(
        result["treatment_rate_interval"]["lower"] - result["control_rate_interval"]["upper"]
    )
    assert result["upper_bound"] == pytest.approx(
        result["treatment_rate_interval"]["upper"] - result["control_rate_interval"]["lower"]
    )
    assert result["direction"] == "positive"
    assert result["alpha_per_arm_per_look"] == pytest.approx(0.005)
    assert result["confidence_level"] == pytest.approx(0.95)
    assert result["coverage_scope"] == "both arm rates across all preregistered looks"


def test_planned_look_is_inconclusive_with_zero_or_one_observation() -> None:
    result = planned_look_bernoulli_difference(0, 1, 1, 1, 1, 3)
    assert result["lower_bound"] < 0 < result["upper_bound"]
    assert result["direction"] == "inconclusive"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((0, 0, 0, 1, 1, 1), "at least one observation"),
        ((2, 1, 0, 1, 1, 1), "control_successes"),
        ((0, 1, 2, 1, 1, 1), "treatment_successes"),
        ((0, 1, 0, 1, 0, 1), "look_number"),
        ((0, 1, 0, 1, 2, 1), "look_number"),
        ((0, 1, 0, 1, 1, 0), "planned_looks"),
        ((0, 1, 0, 1, 1, 1, 1.0), "alpha"),
        ((0, 1, 0, 1, True, 1), "look_number"),
        ((0, 10**1000, 0, 1, 1, 1), "control_n must not exceed"),
        ((0, 1, 0, 1, 1, 10**1000), "planned_looks must not exceed"),
    ],
)
def test_planned_look_rejects_invalid_inputs(args: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        planned_look_bernoulli_difference(*args)


def test_repeated_peeks_keep_null_rejection_rate_bounded() -> None:
    rng = np.random.default_rng(20270101)
    false_positives = 0
    repetitions = 1200
    planned_n = (40, 80, 160)
    for _ in range(repetitions):
        control = rng.binomial(1, 0.2, size=planned_n[-1])
        treatment = rng.binomial(1, 0.2, size=planned_n[-1])
        rejected = False
        for look, n in enumerate(planned_n, start=1):
            result = planned_look_bernoulli_difference(
                int(control[:n].sum()),
                n,
                int(treatment[:n].sum()),
                n,
                look,
                len(planned_n),
                alpha=0.05,
            )
            rejected = rejected or result["zero_excluded"]
        false_positives += rejected

    assert false_positives / repetitions <= 0.065


def test_planned_look_method_detects_a_large_binary_effect() -> None:
    rng = np.random.default_rng(20270102)
    detections = 0
    repetitions = 500
    planned_n = (100, 250, 500)
    for _ in range(repetitions):
        control = rng.binomial(1, 0.2, size=planned_n[-1])
        treatment = rng.binomial(1, 0.4, size=planned_n[-1])
        detected = False
        for look, n in enumerate(planned_n, start=1):
            result = planned_look_bernoulli_difference(
                int(control[:n].sum()),
                n,
                int(treatment[:n].sum()),
                n,
                look,
                len(planned_n),
                alpha=0.05,
            )
            detected = detected or result["zero_excluded"]
        detections += detected

    assert detections / repetitions >= 0.9


def test_sequential_binary_cli_prints_auditable_json() -> None:
    result = CliRunner().invoke(
        app,
        [
            "abtest-sequential-binary",
            "--control-successes",
            "200",
            "--control-n",
            "1000",
            "--treatment-successes",
            "400",
            "--treatment-n",
            "1000",
            "--look-number",
            "3",
            "--planned-looks",
            "5",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["look_number"] == 3
    assert report["planned_looks"] == 5
    assert report["direction"] == "positive"
    assert report["control_rate_interval"]["lower"] <= report["control_rate"]
    assert report["control_rate"] <= report["control_rate_interval"]["upper"]
    assert report["treatment_rate_interval"]["lower"] <= report["treatment_rate"]
    assert report["treatment_rate"] <= report["treatment_rate_interval"]["upper"]


def test_schedule_loader_hashes_and_validates_versioned_schedule(tmp_path) -> None:
    path = tmp_path / "schedule.json"
    path.write_text(
        '{"schema_version":1,"alpha":0.05,"looks":[{"control_n":20,"treatment_n":25}]}',
        encoding="utf-8",
    )

    schedule = load_binary_look_schedule(path)

    assert schedule["planned_looks"] == 1
    assert schedule["looks"][0] == {"control_n": 20, "treatment_n": 25}
    assert len(schedule["sha256"]) == 64


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('{"schema_version":1,"schema_version":1,"alpha":0.05,"looks":[]}', "duplicate JSON key"),
        (
            '{"schema_version":1.0,"alpha":0.05,"looks":[{"control_n":1,"treatment_n":1}]}',
            "schema_version",
        ),
        (
            '{"schema_version":1,"alpha":0.05,"looks":[{"control_n":0,"treatment_n":3}]}',
            "control_n",
        ),
        ('{"schema_version":1,"alpha":1,"looks":[{"control_n":1,"treatment_n":1}]}', "alpha"),
        (
            '{"schema_version":1,"alpha":0.05,"looks":['
            '{"control_n":2,"treatment_n":2},{"control_n":1,"treatment_n":3}]}',
            "cannot decrease",
        ),
    ],
)
def test_schedule_loader_rejects_invalid_json_contract(tmp_path, body: str, message: str) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(body, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_binary_look_schedule(path)


def test_schedule_loader_rejects_sample_sizes_outside_supported_range(tmp_path) -> None:
    path = tmp_path / "oversized.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "alpha": 0.05,
                "looks": [
                    {"control_n": 10**1000, "treatment_n": 1000},
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="control_n must not exceed"):
        load_binary_look_schedule(path)


def test_cli_schedule_checks_sample_sizes_and_reports_hash(tmp_path) -> None:
    schedule = tmp_path / "schedule.json"
    schedule.write_text(
        '{"schema_version":1,"alpha":0.05,'
        '"looks":[{"control_n":10,"treatment_n":12},'
        '{"control_n":20,"treatment_n":24}]}',
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        [
            "abtest-sequential-binary",
            "--control-successes",
            "3",
            "--control-n",
            "10",
            "--treatment-successes",
            "5",
            "--treatment-n",
            "12",
            "--look-number",
            "1",
            "--schedule",
            str(schedule),
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["planned_looks"] == 2
    assert report["schedule_validation"] == "arm sample sizes match the selected preregistered look"
    assert len(report["schedule_sha256"]) == 64

    mismatch = CliRunner().invoke(
        app,
        [
            "abtest-sequential-binary",
            "--control-successes",
            "3",
            "--control-n",
            "11",
            "--treatment-successes",
            "5",
            "--treatment-n",
            "12",
            "--look-number",
            "1",
            "--schedule",
            str(schedule),
        ],
    )
    assert mismatch.exit_code != 0
    assert "do not match the supplied schedule" in mismatch.output
