from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_cluster_size_imbalance import markdown, run_grid


def test_imbalance_grid_is_reproducible_and_holds_sample_size_fixed() -> None:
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
    assert [row["protocol"]["size_profile"] for row in result["scenarios"]] == [
        "equal",
        "moderate",
        "severe",
    ]
    assert {row["protocol"]["sample_size"] for row in result["scenarios"]} == {80}
    assert [row["protocol"]["size_ratio"] for row in result["scenarios"]] == [1, 3, 7]
    assert all(
        row["results"]["cluster_robust_standard_error"]["replicates"] == 3
        for row in result["scenarios"]
    )
    assert "Total sample size stays fixed" in markdown(result)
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
def test_imbalance_grid_rejects_invalid_protocol(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        run_grid(**kwargs)
