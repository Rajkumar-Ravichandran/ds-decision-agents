from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_few_treated_clusters import _simulate, markdown, run_grid


def test_assignment_uses_exact_treated_cluster_count() -> None:
    data = _simulate(
        np.random.default_rng(11),
        n_clusters=20,
        treated_clusters=2,
        rows_per_cluster=4,
        effect=2.0,
        cluster_shock_sd=3.0,
        individual_noise_sd=0.5,
    )

    by_cluster = data.groupby("cluster")["treatment"].first()
    assert int(by_cluster.sum()) == 2
    assert data.groupby("cluster")["treatment"].nunique().max() == 1


def test_few_treated_cluster_grid_is_reproducible_and_serializable() -> None:
    result = run_grid(replicates=3, treated_cluster_counts=(2, 4, 10), seed=19)
    repeated = run_grid(replicates=3, treated_cluster_counts=(2, 4, 10), seed=19)

    assert result == repeated
    assert [row["protocol"]["treated_clusters"] for row in result["scenarios"]] == [2, 4, 10]
    assert all(
        row["results"]["cluster_robust_standard_error"]["successful"] == 3
        for row in result["scenarios"]
    )
    assert all(
        row["exact_randomization_test"]["assignments_enumerated"] == (190, 4845, 184756)[index]
        for index, row in enumerate(result["scenarios"])
    )
    assert all(row["exact_randomization_test"]["replicates"] == 3 for row in result["scenarios"])
    assert "treatment is not confounded" in result["protocol"]["limits"][0]
    assert "Wilson 95%" in markdown(result)
    assert "not confidence-interval coverage" in markdown(result)
    json.dumps(result)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"replicates": 0}, "replicates must be a positive integer"),
        ({"n_clusters": 3}, "n_clusters must be an integer of at least 4"),
        ({"treated_cluster_counts": ()}, "treated_cluster_counts must be a non-empty tuple"),
        ({"treated_cluster_counts": (1,)}, "leave at least 2 clusters in each arm"),
        ({"treated_cluster_counts": (2, 2)}, "must not contain duplicates"),
        ({"rows_per_cluster": 1}, "rows_per_cluster must be an integer of at least 2"),
        ({"cluster_shock_sd": -1.0}, "noise standard deviations must be non-negative"),
        ({"seed": -1}, "seed must be a non-negative integer"),
    ],
)
def test_few_treated_cluster_grid_rejects_invalid_protocol(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        run_grid(**{"replicates": 2, **kwargs})
