import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_clustered_aipw import run


def test_clustered_aipw_simulation_is_reproducible_and_reports_both_methods():
    result = run(replicates=4, n_clusters=40, rows_per_cluster=3, seed=17)
    repeated = run(replicates=4, n_clusters=40, rows_per_cluster=3, seed=17)

    assert result == repeated
    assert result["protocol"]["sample_size"] == 120
    assert result["protocol"]["true_average_treatment_effect"] == 2.0
    assert set(result["results"]) == {
        "iid_standard_error",
        "cluster_robust_standard_error",
    }
    for metrics in result["results"].values():
        assert metrics["successful"] == 4
        assert metrics["failures"] == 0
        assert metrics["coverage"] is not None
    json.dumps(result)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"replicates": 0}, "replicates must be a positive integer"),
        ({"n_clusters": 21}, "n_clusters must be even"),
        ({"rows_per_cluster": 1}, "rows_per_cluster must be an integer of at least 2"),
        ({"seed": -1}, "seed must be a non-negative integer"),
    ],
)
def test_clustered_aipw_simulation_validates_protocol(kwargs, message):
    with pytest.raises(ValueError, match=message):
        run(**kwargs)
