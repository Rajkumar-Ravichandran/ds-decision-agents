from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_cluster_count_sensitivity import markdown, run_grid


def test_cluster_count_grid_is_reproducible_and_keeps_protocol_visible() -> None:
    result = run_grid(replicates=3, cluster_counts=(20, 40), seed=17)
    repeated = run_grid(replicates=3, cluster_counts=(20, 40), seed=17)

    assert result == repeated
    assert result["protocol"]["cluster_counts"] == [20, 40]
    assert [row["protocol"]["clusters"] for row in result["scenarios"]] == [20, 40]
    assert all(row["results"]["cluster_robust_standard_error"]["replicates"] == 3 for row in result["scenarios"])
    assert "does not test unequal cluster sizes" in markdown(result)
    json.dumps(result)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"replicates": 0}, "replicates must be a positive integer"),
        ({"cluster_counts": ()}, "cluster_counts must be a non-empty tuple"),
        ({"cluster_counts": (20, 21)}, "each cluster count must be an even integer of at least 20"),
        ({"cluster_counts": (20, 20)}, "cluster_counts must not contain duplicates"),
        ({"rows_per_cluster": 1}, "rows_per_cluster must be an integer of at least 2"),
        ({"seed": -1}, "seed must be a non-negative integer"),
    ],
)
def test_cluster_count_grid_rejects_invalid_protocol(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        run_grid(**kwargs)
