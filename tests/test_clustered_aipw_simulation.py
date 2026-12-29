import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_clustered_aipw import _markdown, _summarize, run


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
        assert metrics["attempted_count"] == 4
        assert metrics["successful"] == 4
        assert metrics["failures"] == 0
        assert metrics["failure_rate"] == 0
        assert metrics["successful_and_covered_rate"] == metrics["coverage"]
        assert metrics["coverage"] is not None
    json.dumps(result)


def test_clustered_aipw_reports_failures_separately_from_conditional_coverage():
    metrics = _summarize(
        [
            {
                "error": None,
                "estimate": 2.1,
                "truth": 2.0,
                "covered": True,
                "se": 0.2,
                "width": 0.8,
            },
            {
                "error": None,
                "estimate": 2.5,
                "truth": 2.0,
                "covered": False,
                "se": 0.3,
                "width": 1.2,
            },
            {"error": "fit failed"},
        ]
    )

    assert metrics["attempted_count"] == 3
    assert metrics["success_count"] == 2
    assert metrics["failure_count"] == 1
    assert metrics["failure_rate"] == pytest.approx(1 / 3)
    assert metrics["coverage"] == 0.5
    assert metrics["successful_and_covered_rate"] == pytest.approx(1 / 3)
    markdown = _markdown(
        {
            "protocol": {
                "seed": 1,
                "replicates": 3,
                "clusters": 20,
                "rows_per_cluster": 2,
                "cluster_shock_sd": 3,
                "true_average_treatment_effect": 2,
                "limits": [],
            },
            "results": {"test": metrics},
        }
    )
    assert "1/3 (0.333)" in markdown
    assert "0.333" in markdown
    assert "not standard CI coverage" in markdown


def test_clustered_aipw_markdown_handles_no_attempts():
    markdown = _markdown(
        {
            "protocol": {
                "seed": 1,
                "replicates": 0,
                "clusters": 20,
                "rows_per_cluster": 2,
                "cluster_shock_sd": 3,
                "true_average_treatment_effect": 2,
                "limits": [],
            },
            "results": {"test": _summarize([])},
        }
    )

    assert "0/0 (n/a)" in markdown
    assert "| n/a | n/a | n/a |" in markdown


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
