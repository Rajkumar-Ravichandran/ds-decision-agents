import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_aipw_doubly_robust import _markdown, _summarize, _wilson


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
