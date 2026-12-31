from __future__ import annotations

from math import sqrt

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from dsal.causal.cluster_standardization import cluster_standardized_mean_difference


def _rows(
    treatment: list[int],
    outcome: list[float],
    *,
    sizes: list[int] | None = None,
    covariate: list[float] | None = None,
    probability: list[float] | None = None,
) -> pd.DataFrame:
    sizes = sizes or [1] * len(treatment)
    covariate = covariate or [0.0] * len(treatment)
    probability = probability or [0.5] * len(treatment)
    rows = []
    for index, (assigned, value, size, x, chance) in enumerate(
        zip(treatment, outcome, sizes, covariate, probability, strict=True)
    ):
        rows.extend(
            {
                "site": f"site-{index}",
                "assigned": assigned,
                "outcome": value,
                "baseline_x": x,
                "probability": chance,
            }
            for _ in range(size)
        )
    return pd.DataFrame(rows)


def _weighted_arm_difference(
    treatment: np.ndarray, outcome: np.ndarray, weights: np.ndarray
) -> float:
    return float(
        np.average(outcome[treatment == 1], weights=weights[treatment == 1])
        - np.average(outcome[treatment == 0], weights=weights[treatment == 0])
    )


@pytest.mark.parametrize(
    ("estimand", "expected"),
    [
        ("cluster_average", -6.0),
        # The individual-weighted estimator is a residual-corrected standardized
        # contrast; it is not the raw participant-weighted difference in means.
        ("individual_average", -6.0),
    ],
)
def test_intercept_treatment_model_matches_the_arm_mean_estimand(estimand, expected) -> None:
    data = _rows(
        [1, 1, 1, 0, 0, 0],
        [1.0, 3.0, 2.0, 8.0, 7.0, 9.0],
        sizes=[1, 2, 3, 4, 5, 6],
    )

    result = cluster_standardized_mean_difference(
        data, "assigned", "outcome", "site", "probability", estimand=estimand
    )

    assert result.estimate == pytest.approx(expected)
    assert result.treated_clusters == 3
    assert result.control_clusters == 3
    assert result.clusters == 6
    assert result.observations == 21
    assert result.to_dict()["estimand"] == estimand


def test_jackknife_interval_matches_manual_delete_one_cluster_calculation() -> None:
    treatment = np.array([1, 1, 1, 0, 0, 0])
    outcome = np.array([1.0, 3.0, 2.0, 8.0, 7.0, 9.0])
    sizes = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    data = _rows(treatment.tolist(), outcome.tolist(), sizes=sizes.astype(int).tolist())

    result = cluster_standardized_mean_difference(
        data,
        "assigned",
        "outcome",
        "site",
        "probability",
        estimand="cluster_average",
    )
    deletions = np.array(
        [
            _weighted_arm_difference(
                np.delete(treatment, index),
                np.delete(outcome, index),
                np.ones(len(treatment) - 1),
            )
            for index in range(len(treatment))
        ]
    )
    expected_se = sqrt((len(treatment) - 1) / len(treatment) * np.square(deletions - deletions.mean()).sum())
    critical = student_t.ppf(0.975, df=len(treatment) - 1)

    assert result.standard_error == pytest.approx(expected_se)
    assert result.confidence_lower == pytest.approx(result.estimate - critical * expected_se)
    assert result.confidence_upper == pytest.approx(result.estimate + critical * expected_se)
    assert 0 <= result.p_value <= 1


def test_covariate_adjusted_estimate_uses_observed_arm_residual_correction() -> None:
    treatment = np.array([1, 0, 1, 0, 0, 1], dtype=float)
    outcome = np.array([3.2, 4.1, 5.8, 8.0, 9.5, 7.4])
    covariate = np.array([-2.0, -1.0, 0.5, 1.0, 2.0, 3.0])
    probability = np.array([0.3, 0.4, 0.45, 0.55, 0.6, 0.7])
    data = _rows(
        treatment.astype(int).tolist(),
        outcome.tolist(),
        covariate=covariate.tolist(),
        probability=probability.tolist(),
    )

    result = cluster_standardized_mean_difference(
        data,
        "assigned",
        "outcome",
        "site",
        "probability",
        covariates=("baseline_x",),
    )
    design = np.column_stack((np.ones(len(treatment)), treatment, covariate))
    beta, *_ = np.linalg.lstsq(design, outcome, rcond=None)
    pred_zero = np.column_stack((np.ones(len(treatment)), np.zeros(len(treatment)), covariate)) @ beta
    pred_one = np.column_stack((np.ones(len(treatment)), np.ones(len(treatment)), covariate)) @ beta
    mu_zero = np.mean(
        pred_zero + (treatment == 0) * (outcome - pred_zero) / (1 - probability)
    )
    mu_one = np.mean(pred_one + (treatment == 1) * (outcome - pred_one) / probability)

    assert result.control_mean == pytest.approx(mu_zero)
    assert result.treated_mean == pytest.approx(mu_one)
    assert result.estimate == pytest.approx(mu_one - mu_zero)


def test_cluster_and_individual_estimands_are_distinct_when_sizes_and_effects_vary() -> None:
    sizes = [1, 2, 4, 6, 9, 12]
    baseline = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    treatment = [1, 0, 1, 0, 0, 1]
    outcomes = [2.0, 3.0, 3.0, 9.0, 10.0, 7.0]
    data = _rows(treatment, outcomes, sizes=sizes, covariate=baseline)

    cluster_result = cluster_standardized_mean_difference(
        data, "assigned", "outcome", "site", "probability", estimand="cluster_average"
    )
    individual_result = cluster_standardized_mean_difference(
        data, "assigned", "outcome", "site", "probability", estimand="individual_average"
    )

    assert cluster_result.estimate != pytest.approx(individual_result.estimate)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda data: data.assign(assigned=np.where(data.index == 0, 0, data["assigned"])), "constant within each cluster"),
        (lambda data: data.assign(probability=np.where(data.index == 0, 0.6, data["probability"])), "constant within each cluster"),
        (lambda data: data.assign(probability=0.0), "strictly between 0 and 1"),
        (lambda data: data.assign(outcome=np.inf), "finite numeric values"),
        (lambda data: data.assign(baseline_x="not-numeric"), "numeric values"),
    ],
)
def test_rejects_invalid_cluster_trial_inputs(change, message) -> None:
    data = _rows(
        [1, 1, 0, 0, 1, 0],
        [1, 2, 4, 5, 3, 6],
        sizes=[2, 1, 1, 1, 1, 1],
        covariate=[0, 1, 2, 3, 4, 5],
    )

    with pytest.raises((ValueError, TypeError), match=message):
        cluster_standardized_mean_difference(
            change(data),
            "assigned",
            "outcome",
            "site",
            "probability",
            covariates=("baseline_x",),
        )


def test_rejects_rank_deficient_model_and_insufficient_arm_sizes() -> None:
    rank_deficient = _rows(
        [1, 0, 1, 0, 1, 0],
        [1, 2, 3, 4, 5, 6],
        covariate=[1, 1, 1, 1, 1, 1],
    )
    with pytest.raises(ValueError, match="rank deficient"):
        cluster_standardized_mean_difference(
            rank_deficient,
            "assigned",
            "outcome",
            "site",
            "probability",
            covariates=("baseline_x",),
        )

    too_few_in_arm = _rows([1, 0, 0, 0, 0, 0], [1, 2, 3, 4, 5, 6])
    with pytest.raises(ValueError, match="two treated and two control"):
        cluster_standardized_mean_difference(
            too_few_in_arm, "assigned", "outcome", "site", "probability"
        )


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, float("nan"), True])
def test_rejects_invalid_confidence_level(confidence_level) -> None:
    data = _rows([1, 1, 1, 0, 0, 0], [1, 2, 3, 4, 5, 6])

    with pytest.raises(ValueError, match="confidence_level"):
        cluster_standardized_mean_difference(
            data,
            "assigned",
            "outcome",
            "site",
            "probability",
            confidence_level=confidence_level,
        )
