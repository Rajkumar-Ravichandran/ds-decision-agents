from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.evaluate_did_few_cluster_coverage import (
    _cluster_jackknife_se,
    _exact_ri_confidence_hull,
    _fixed_count_assignment_matrix,
    run_grid,
)


def test_few_cluster_did_study_is_deterministic_and_reports_all_intervals():
    first = run_grid(replicates=4, cluster_counts=(8,), seed=123)
    second = run_grid(replicates=4, cluster_counts=(8,), seed=123)

    assert first == second
    assert first["protocol"]["replicates_per_scenario"] == 4
    assert [scenario["treated_clusters"] for scenario in first["scenarios"]] == [2, 4]
    for scenario in first["scenarios"]:
        assert set(scenario["methods"]) == {
            "normal_1.96",
            "t_clusters_minus_1",
            "jackknife_t_clusters_minus_1",
        }
        assert scenario["exact_randomization_test"]["tested_replicates"] == 4
        assert scenario["exact_randomization_ci"]["tested_replicates"] == 4
        assert 0 <= scenario["exact_randomization_ci"]["coverage"] <= 1
        for result in scenario["methods"].values():
            assert result["successful_replicates"] == 4
            assert 0 <= result["coverage"] <= 1
            assert result["mean_interval_width"] > 0


def test_delete_one_cluster_jackknife_matches_literal_leave_one_out_calculation():
    changes = [1.0, 4.0, 2.0, 8.0, 3.0]
    treated = [1, 1, 0, 0, 0]
    rows = []
    for unit, (change, assignment) in enumerate(zip(changes, treated, strict=True)):
        rows.extend(
            [
                {"unit": unit, "period": 0, "treatment": 0, "outcome": 0.0},
                {"unit": unit, "period": 1, "treatment": 0, "outcome": 0.0},
                {
                    "unit": unit,
                    "period": 2,
                    "treatment": assignment,
                    "outcome": change,
                },
                {
                    "unit": unit,
                    "period": 3,
                    "treatment": assignment,
                    "outcome": change,
                },
            ]
        )
    panel = pd.DataFrame(rows)
    assignment = pd.Series(treated, dtype=bool)
    change_values = pd.Series(changes, dtype=float)
    leave_one_out = []
    for index in range(len(changes)):
        keep = assignment.index != index
        leave_one_out.append(
            change_values[keep & assignment].mean() - change_values[keep & ~assignment].mean()
        )
    expected = ((len(changes) - 1) / len(changes) * sum(
        (estimate - sum(leave_one_out) / len(leave_one_out)) ** 2
        for estimate in leave_one_out
    )) ** 0.5

    assert _cluster_jackknife_se(panel) == pytest.approx(expected)


def test_exact_randomization_confidence_hull_inverts_the_enumerated_test():
    changes = pd.Series([1.0, 4.0, 2.0, 8.0, 3.0, 9.0, 7.0, 5.0]).to_numpy()
    treated = pd.Series([1, 1, 0, 0, 0, 0, 0, 0]).to_numpy()
    assignments = _fixed_count_assignment_matrix(len(changes), int(treated.sum()))
    result = _exact_ri_confidence_hull(changes, treated, assignments)

    estimate = changes[treated == 1].mean() - changes[treated == 0].mean()
    assert result["lower"] <= estimate <= result["upper"]
    assert result["assignments_enumerated"] == len(assignments)
    assert result["accepted_components"] >= 1
    for null_effect in np.linspace(result["lower"] - 1, result["upper"] + 1, 401):
        adjusted = changes - null_effect * treated
        observed = adjusted[treated == 1].mean() - adjusted[treated == 0].mean()
        permuted = (
            assignments @ adjusted / treated.sum()
            - (adjusted.sum() - assignments @ adjusted) / (len(changes) - treated.sum())
        )
        p_value = (abs(permuted) >= abs(observed) - 1e-12 * max(1, abs(observed))).mean()
        accepted = p_value >= 0.05
        inside_hull = result["lower"] <= null_effect <= result["upper"]
        if accepted:
            assert inside_hull
        if result["accepted_components"] == 1:
            assert inside_hull == accepted


@pytest.mark.parametrize("offset", [1e8, 1e12])
def test_exact_randomization_confidence_hull_is_invariant_to_common_outcome_offset(offset):
    changes = np.arange(8, dtype=float)
    treated = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    assignments = _fixed_count_assignment_matrix(len(changes), int(treated.sum()))

    centered = _exact_ri_confidence_hull(changes, treated, assignments)
    shifted = _exact_ri_confidence_hull(changes + offset, treated, assignments)

    assert shifted["lower"] == pytest.approx(centered["lower"], abs=1e-10)
    assert shifted["upper"] == pytest.approx(centered["upper"], abs=1e-10)
    assert shifted["accepted_components"] == centered["accepted_components"]


def test_exact_randomization_confidence_hull_handles_negative_unit_slope():
    changes = np.array([1.0, 4.0, 2.0, 8.0, 3.0, 9.0, 7.0, 5.0])
    treated = np.array([1, 1, 1, 1, 1, 1, 0, 0])
    assignments = _fixed_count_assignment_matrix(len(changes), int(treated.sum()))
    result = _exact_ri_confidence_hull(changes, treated, assignments)

    for null_effect in np.linspace(result["lower"] - 1, result["upper"] + 1, 401):
        adjusted = changes - null_effect * treated
        observed = adjusted[treated == 1].mean() - adjusted[treated == 0].mean()
        permuted = (
            assignments @ adjusted / treated.sum()
            - (adjusted.sum() - assignments @ adjusted) / (len(changes) - treated.sum())
        )
        p_value = (np.abs(permuted) >= abs(observed) - 1e-12 * max(1, abs(observed))).mean()
        accepted = p_value >= 0.05
        inside_hull = result["lower"] <= null_effect <= result["upper"]
        if accepted:
            assert inside_hull
        if result["accepted_components"] == 1:
            assert inside_hull == accepted


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"replicates": 0}, "replicates"),
        ({"cluster_counts": ()}, "cluster_counts"),
        ({"cluster_counts": (7,)}, "at least 8"),
        ({"cluster_counts": (8, 8)}, "duplicates"),
        ({"seed": -1}, "seed"),
        ({"cluster_trend_sd": -1.0}, "noise standard deviations"),
        ({"effect": "invalid"}, "effect must be finite"),
        ({"effect": float("nan")}, "effect must be finite"),
    ],
)
def test_few_cluster_did_study_rejects_invalid_inputs(kwargs, message):
    options = {"replicates": 2, "cluster_counts": (8,), **kwargs}
    with pytest.raises(ValueError, match=message):
        run_grid(**options)
