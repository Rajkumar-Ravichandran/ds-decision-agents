from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.evaluate_did_effect_heterogeneity import (
    _simulate_heterogeneous_panel,
    render_markdown,
    run_grid,
)
from experiments.evaluate_did_few_cluster_coverage import _simulate_panel


def test_heterogeneous_simulation_applies_cluster_effects_to_assigned_post_rows() -> None:
    options = {
        "clusters": 8,
        "treated_clusters": 2,
        "cluster_trend_sd": 2.0,
        "individual_noise_sd": 1.0,
    }
    base_rng = np.random.default_rng(31)
    base = _simulate_panel(base_rng, effect=0.0, **options)
    expected_effects = base_rng.normal(2.0, 5.0, size=options["clusters"])

    actual, target = _simulate_heterogeneous_panel(
        np.random.default_rng(31),
        mean_effect=2.0,
        effect_heterogeneity_sd=5.0,
        **options,
    )

    expected_delta = expected_effects[base["unit"].to_numpy()] * base["treatment"].to_numpy()
    assert np.allclose(actual["outcome"].to_numpy() - base["outcome"].to_numpy(), expected_delta)
    assert target == pytest.approx(float(expected_effects.mean()))


def test_heterogeneity_study_is_deterministic_and_labels_sharp_null_diagnostic() -> None:
    options = {
        "replicates": 2,
        "cluster_counts": (8,),
        "effect_heterogeneity_sd": 3.0,
        "seed": 44,
    }
    first = run_grid(**options)
    second = run_grid(**options)

    assert first == second
    assert first["protocol"]["target_estimand"] == (
        "finite-population average cluster treatment effect per replicate"
    )
    assert first["protocol"]["effect_heterogeneity_sd"] == 3.0
    assert first["protocol"]["nominal_interval_level"] == 0.95
    assert first["protocol"]["max_exact_randomization_assignments"] == 10_000
    assert all(
        scenario["sharp_null_randomization_interval"]["interpretation"].startswith(
            "diagnostic only"
        )
        for scenario in first["scenarios"]
    )
    assert "does not have a nominal coverage guarantee" in render_markdown(first)


def test_heterogeneity_study_marks_exact_enumeration_limit() -> None:
    result = run_grid(
        replicates=1,
        cluster_counts=(20,),
        effect_heterogeneity_sd=5.0,
        seed=9,
    )

    scenario = next(row for row in result["scenarios"] if row["treated_clusters"] == 10)
    assert scenario["sharp_null_randomization_interval"]["replicates"] == 0
    assert "exceeds 10000 assignments" in scenario["sharp_null_randomization_interval"]["status"]


def test_checked_in_heterogeneity_report_matches_its_json_results() -> None:
    report_dir = (
        Path(__file__).parents[1]
        / "docs/evaluations/few-treated-cluster-did-effect-heterogeneity-20261230"
    )
    result = json.loads(
        (report_dir / "few-treated-cluster-did-effect-heterogeneity.json").read_text(
            encoding="utf-8"
        )
    )

    assert render_markdown(result) == (
        report_dir / "few-treated-cluster-did-effect-heterogeneity.md"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"replicates": 0}, "replicates"),
        ({"cluster_counts": ()}, "cluster_counts"),
        ({"cluster_counts": (7,)}, "at least 8"),
        ({"cluster_counts": (8, 8)}, "duplicates"),
        ({"seed": -1}, "seed"),
        ({"effect_heterogeneity_sd": 0.0}, "greater than zero"),
        ({"effect_heterogeneity_sd": float("nan")}, "finite"),
        ({"cluster_trend_sd": -1.0}, "noise standard deviations"),
    ],
)
def test_heterogeneity_study_rejects_invalid_inputs(kwargs, message: str) -> None:
    options = {"replicates": 1, "cluster_counts": (8,), **kwargs}
    with pytest.raises(ValueError, match=message):
        run_grid(**options)
