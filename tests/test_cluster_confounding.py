from __future__ import annotations

import json

import pytest

from experiments.evaluate_cluster_confounding import _simulate, markdown, run_grid


def test_simulated_treatment_and_confounder_are_cluster_level():
    import numpy as np

    data = _simulate(
        np.random.default_rng(71),
        n_clusters=60,
        rows_per_cluster=4,
        true_effect=2.0,
        propensity_quadratic=0.0,
        outcome_quadratic=0.0,
        cluster_shock_sd=1.5,
        individual_noise_sd=0.8,
    )

    assert data.groupby("cluster")["treatment"].nunique().max() == 1
    assert data.groupby("cluster")["z"].nunique().max() == 1


def test_cluster_confounding_grid_is_deterministic_and_auditable():
    first = run_grid(replicates=3, n_clusters=60, rows_per_cluster=4, seed=71)
    second = run_grid(replicates=3, n_clusters=60, rows_per_cluster=4, seed=71)

    assert first == second
    assert json.loads(json.dumps(first)) == first
    assert [scenario["scenario"] for scenario in first["scenarios"]] == [
        "both_nuisance_models_correct",
        "propensity_model_correct",
        "outcome_model_correct",
        "both_nuisance_models_misspecified",
    ]
    for scenario in first["scenarios"]:
        assert 0 <= scenario["propensity_support"]["p05"]
        assert scenario["propensity_support"]["p05"] <= scenario["propensity_support"]["p95"] <= 1
        assert set(scenario["results"]) == {
            "unadjusted_clustered_aipw",
            "z_adjusted_clustered_aipw",
        }
        for result in scenario["results"].values():
            assert result["replicates"] == 3
            assert result["successful"] + result["failures"] == 3
    assert (
        "does not test CR2 or wild-cluster-bootstrap inference" in first["protocol"]["limits"][-2]
    )
    assert "Coverage" in markdown(first)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"replicates": 0}, "replicates"),
        ({"n_clusters": 19}, "n_clusters"),
        ({"rows_per_cluster": 1}, "rows_per_cluster"),
        ({"seed": -1}, "seed"),
        ({"cluster_shock_sd": -0.1}, "noise standard deviations"),
    ],
)
def test_cluster_confounding_grid_rejects_invalid_protocol(kwargs, message):
    with pytest.raises(ValueError, match=message):
        run_grid(**kwargs)
