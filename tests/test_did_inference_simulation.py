from __future__ import annotations

import pytest

from experiments.evaluate_did_few_cluster_coverage import run_grid


def test_few_cluster_did_study_is_deterministic_and_reports_both_intervals():
    first = run_grid(replicates=4, cluster_counts=(8,), seed=123)
    second = run_grid(replicates=4, cluster_counts=(8,), seed=123)

    assert first == second
    assert first["protocol"]["replicates_per_scenario"] == 4
    assert [scenario["treated_clusters"] for scenario in first["scenarios"]] == [2, 4]
    for scenario in first["scenarios"]:
        assert set(scenario["methods"]) == {"normal_1.96", "t_clusters_minus_1"}
        assert scenario["exact_randomization_test"]["tested_replicates"] == 4
        for result in scenario["methods"].values():
            assert result["successful_replicates"] == 4
            assert 0 <= result["coverage"] <= 1
            assert result["mean_interval_width"] > 0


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
