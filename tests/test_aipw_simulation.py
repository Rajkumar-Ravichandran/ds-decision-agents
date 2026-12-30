import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_aipw_doubly_robust import (
    _markdown,
    _simulate,
    _summarize,
    _wilson,
    run,
)


def test_aipw_summary_reports_conditional_and_all_run_rates():
    rows = [
        {
            "estimate": 2.0,
            "truth": 2.0,
            "covered": True,
            "share_clipped_propensity": 0.0,
            "error": None,
        },
        {
            "estimate": 3.0,
            "truth": 2.0,
            "covered": False,
            "share_clipped_propensity": 0.1,
            "error": None,
        },
        {
            "estimate": None,
            "truth": 2.0,
            "covered": False,
            "share_clipped_propensity": None,
            "error": "RuntimeError: estimator failed",
        },
        {
            "estimate": None,
            "truth": 2.0,
            "covered": False,
            "share_clipped_propensity": None,
            "error": "RuntimeError: estimator failed",
        },
    ]

    summary = _summarize(rows)

    assert summary["coverage"] == 0.5
    assert summary["success_rate"] == 0.5
    assert summary["usable_coverage_rate"] == 0.25
    assert summary["covered"] == 1
    assert summary["success_rate_wilson_95"] == _wilson(2, 4)

    markdown = _markdown(
        {
            "protocol": {
                "seed": 1,
                "replicates_per_case": 4,
                "sample_size": 100,
                "limits": [],
            },
            "results": {"case": {"estimator": summary}},
        }
    )
    assert "Coverage is conditional on a successful estimate." in markdown
    assert "Coverage Wilson 95%" in markdown
    assert "Success Wilson 95%" in markdown
    assert "Usable coverage Wilson 95%" in markdown
    assert "0.500 (1/2)" in markdown
    assert "0.500 (2/4)" in markdown
    assert "0.250 (1/4)" in markdown


def test_aipw_summary_handles_zero_successes():
    summary = _summarize(
        [
            {
                "estimate": None,
                "truth": 2.0,
                "covered": False,
                "share_clipped_propensity": None,
                "error": "RuntimeError: estimator failed",
            }
        ]
    )

    assert summary["success_rate"] == 0.0
    assert summary["success_rate_wilson_95"] == _wilson(0, 1)
    assert summary["coverage"] is None
    assert summary["coverage_wilson_95"] is None
    assert summary["usable_coverage_rate"] == 0.0


def test_poor_overlap_case_reports_weight_and_effective_sample_diagnostics():
    result = run(replicates=4, n=1000, seed=17)
    metrics = result["results"]["poor_overlap_correct_nuisance_models"]["cross_fitted_aipw"]
    heterogeneous_case = "poor_overlap_heterogeneous_effect_correct_nuisance_models"
    heterogeneous = result["results"][heterogeneous_case]

    assert metrics["successful"] == 4
    assert metrics["mean_share_extreme_propensity"] > 0.2
    assert metrics["mean_share_clipped_propensity"] > 0.05
    assert metrics["mean_ess_treated"] < 150
    assert metrics["mean_ess_control"] < 150
    assert metrics["mean_max_weight"] > 10
    assert (
        "finite-sample overlap stress test"
        in result["protocol"]["cases"]["poor_overlap_correct_nuisance_models"]
    )
    assert set(heterogeneous) == {"cross_fitted_aipw", "ipw", "regression_adjustment"}
    assert all(summary["replicates"] == 4 for summary in heterogeneous.values())
    assert all(summary["successful"] == 4 for summary in heterogeneous.values())
    heterogeneous_aipw = heterogeneous["cross_fitted_aipw"]
    assert heterogeneous_aipw["mean_share_extreme_propensity"] > 0.2
    assert heterogeneous_aipw["mean_share_clipped_propensity"] > 0.05
    assert heterogeneous_aipw["mean_ess_treated"] < 150
    assert heterogeneous_aipw["mean_ess_control"] < 150
    assert all(summary["rmse"] is not None for summary in heterogeneous.values())
    report = _markdown(result)
    for estimator in heterogeneous:
        assert f"| `{heterogeneous_case}` | `{estimator}` |" in report


def test_heterogeneous_overlap_case_uses_population_average_effect_truth():
    frame, truth = _simulate(
        "poor_overlap_heterogeneous_effect_correct_nuisance_models",
        np.random.default_rng(81),
        5000,
    )

    assert truth == 2.0
    assert frame["true_effect"].tolist() == pytest.approx(2.0 + 1.5 * frame["x"])
    assert frame["true_effect"].mean() == pytest.approx(truth, abs=0.1)
    assert frame["true_effect"].std() > 1.4
