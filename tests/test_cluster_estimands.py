from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_cluster_estimands import markdown, run_grid
from experiments.evaluate_cluster_size_imbalance import _simulate


def test_simulated_cluster_effect_matches_size_function() -> None:
    data = _simulate(
        np.random.default_rng(11),
        n_clusters=20,
        size_profile=(1, 7),
        effect=2.0,
        cluster_shock_sd=0.0,
        individual_noise_sd=0.0,
        size_heterogeneous_effect=True,
    )

    for _cluster_id, group in data.groupby("cluster"):
        cluster_size = len(group)
        if group["treatment"].iloc[0] == 1:
            assert np.allclose(group["outcome"], 2.0 + 0.5 * cluster_size)
        else:
            assert np.allclose(group["outcome"], 0.0)


def test_heterogeneous_effects_separate_row_and_cluster_ate_targets() -> None:
    result = run_grid(
        replicates=3,
        cluster_counts=(20,),
        size_profiles=("equal", "moderate", "severe"),
        seed=17,
    )
    repeated = run_grid(
        replicates=3,
        cluster_counts=(20,),
        size_profiles=("equal", "moderate", "severe"),
        seed=17,
    )

    assert result == repeated
    scenarios = result["scenarios"]
    assert [scenario["protocol"]["row_weighted_ate"] for scenario in scenarios] == [4, 4.5, 5.125]
    assert [scenario["protocol"]["cluster_weighted_ate"] for scenario in scenarios] == [4, 4, 4]
    assert [scenario["protocol"]["row_minus_cluster_ate"] for scenario in scenarios] == [0, 0.5, 1.125]
    assert all(
        scenario["results"]["cluster_robust_standard_error"]["successful"] == 3
        for scenario in scenarios
    )
    assert "AIPW coverage is scored against the row-weighted ATE" in markdown(result)
    assert "Coverage of row ATE" in markdown(result)
    json.dumps(result)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"replicates": 0}, "replicates must be a positive integer"),
        ({"cluster_counts": ()}, "cluster_counts must be a non-empty tuple"),
        ({"cluster_counts": (20, 21)}, "each cluster count must be an even integer of at least 20"),
        ({"cluster_counts": (20, 20)}, "cluster_counts must not contain duplicates"),
        ({"size_profiles": ()}, "size_profiles must be a non-empty tuple"),
        ({"size_profiles": ("unknown",)}, "size_profiles must use equal, moderate, or severe"),
        ({"size_profiles": ("equal", "equal")}, "size_profiles must not contain duplicates"),
        ({"seed": -1}, "seed must be a non-negative integer"),
    ],
)
def test_heterogeneous_effect_grid_rejects_invalid_protocol(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        run_grid(**kwargs)
