from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from dsal.abtest.stats_tools import planned_look_bernoulli_difference
from dsal.decide_cli import app


def test_planned_look_interval_is_bounded_and_reports_scope() -> None:
    result = planned_look_bernoulli_difference(200, 1000, 400, 1000, 3, 5)

    assert result["estimate"] == pytest.approx(0.2)
    assert -1 <= result["lower_bound"] < result["estimate"] < result["upper_bound"] <= 1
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
                int(control[:n].sum()), n, int(treatment[:n].sum()), n,
                look, len(planned_n), alpha=0.05,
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
                int(control[:n].sum()), n, int(treatment[:n].sum()), n,
                look, len(planned_n), alpha=0.05,
            )
            detected = detected or result["zero_excluded"]
        detections += detected

    assert detections / repetitions >= 0.9


def test_sequential_binary_cli_prints_auditable_json() -> None:
    result = CliRunner().invoke(
        app,
        [
            "abtest-sequential-binary",
            "--control-successes", "200",
            "--control-n", "1000",
            "--treatment-successes", "400",
            "--treatment-n", "1000",
            "--look-number", "3",
            "--planned-looks", "5",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["look_number"] == 3
    assert report["planned_looks"] == 5
    assert report["direction"] == "positive"

