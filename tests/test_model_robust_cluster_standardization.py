from __future__ import annotations

from pathlib import Path
from runpy import run_path

import numpy as np

from dsal.causal.cluster_standardization import _jackknife_variation_is_numerically_zero

_evaluator = run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "evaluate_model_robust_cluster_standardization.py"
    )
)


def test_unadjusted_jackknife_marks_zero_spread_interval_unavailable() -> None:
    estimate, lower, upper = _evaluator["_jackknife_interval"](
        np.array([1, 1, 1, 0, 0, 0]),
        np.array([2.0, 2.0, 2.0, 0.0, 0.0, 0.0]),
        np.ones(6),
    )

    assert estimate == 2.0
    assert lower is None
    assert upper is None


def test_jackknife_tolerance_catches_roundoff_but_keeps_real_spread() -> None:
    assert _jackknife_variation_is_numerically_zero(
        2.0, np.array([2.0, 2.0 + 5e-15, 2.0 - 5e-15])
    )
    assert not _jackknife_variation_is_numerically_zero(
        2.0, np.array([2.0, 2.0 + 1e-12, 2.0 - 1e-12])
    )


def test_jackknife_degeneracy_check_is_invariant_to_effect_units() -> None:
    estimate = 1e-16
    deletion_estimates = np.array([1e-16, 2e-15])

    assert not _jackknife_variation_is_numerically_zero(estimate, deletion_estimates)
    assert not _jackknife_variation_is_numerically_zero(
        estimate * 1e6, deletion_estimates * 1e6
    )


def test_summary_keeps_degenerate_point_estimate_but_excludes_its_interval() -> None:
    key = "balanced/cluster_average/model_robust"
    summary = _evaluator["_summarize"](
        {
            key: [
                {"estimate": 1.0, "truth": 0.0, "covered": True, "width": 2.0},
                {"estimate": 3.0, "truth": 1.0, "covered": None, "width": None},
            ]
        },
        {key: 0},
        {key: 1},
    )[key]

    assert summary["successful_estimates"] == 2
    assert summary["estimation_failures"] == 0
    assert summary["inference_successful"] == 1
    assert summary["inference_failures"] == 1
    assert summary["bias"] == 1.5
    assert summary["rmse"] == np.sqrt(2.5)
    assert summary["coverage"] == 1.0
    assert summary["mean_interval_width"] == 2.0
