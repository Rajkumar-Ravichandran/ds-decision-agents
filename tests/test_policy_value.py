import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from dsal.causal.estimators import (
    PolicyValueResult,
    _clustered_policy_folds,
    cross_fitted_policy_value,
    cross_fitted_policy_value_by_group,
)


def make_policy_data(n: int = 8000, seed: int = 41) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    positive = (x > 0).astype(int)
    propensity = 1 / (1 + np.exp(-(-0.2 + 0.8 * x)))
    treatment = rng.binomial(1, propensity)
    effect = -1.0 + 3.0 * positive
    outcome = 0.5 * x + treatment * effect + rng.normal(size=n)
    return pd.DataFrame(
        {
            "treatment": treatment,
            "outcome": outcome,
            "x": x,
            "positive": positive,
            "policy": positive,
        }
    )


def test_policy_value_recovers_policy_and_paired_baseline_lifts() -> None:
    data = make_policy_data()

    result = cross_fitted_policy_value(
        data, "treatment", "outcome", ["x", "positive"], "policy", seed=12
    )

    # The policy treats x > 0, where the effect is +2. The average policy value is 1.
    assert result.policy.estimate == pytest.approx(1.0, abs=0.10)
    assert result.treat_all.estimate == pytest.approx(0.5, abs=0.10)
    assert result.treat_none.estimate == pytest.approx(0.0, abs=0.10)
    assert result.improvement_vs_treat_all.estimate == pytest.approx(0.5, abs=0.10)
    assert result.improvement_vs_treat_none.estimate == pytest.approx(1.0, abs=0.10)
    assert result.improvement_vs_treat_all.se < 0.08
    assert result.policy.diagnostics["matched_rows"] > len(data) * 0.35
    assert result.policy.diagnostics["policy_weight_ess"] > 1000
    assert result.to_dict()["improvement_vs_treat_all"]["method"] == "dr_policy_minus_treat_all"


def test_policy_value_is_robust_when_one_nuisance_model_is_correct() -> None:
    rng = np.random.default_rng(72)
    n = 6000
    x = rng.normal(size=n)
    positive = (x > 0).astype(int)
    policy = positive

    # The propensity model is correct; the linear outcome model omits x squared.
    propensity = 1 / (1 + np.exp(-(-0.2 + 0.8 * x + 0.6 * positive)))
    treatment = rng.binomial(1, propensity)
    outcome = 1.5 * x**2 + 0.3 * x + treatment * (-1.0 + 3.0 * positive)
    outcome += rng.normal(size=n)
    correct_propensity = pd.DataFrame(
        {"t": treatment, "y": outcome, "x": x, "positive": positive, "policy": policy}
    )
    result = cross_fitted_policy_value(
        correct_propensity, "t", "y", ["x", "positive"], "policy", seed=8
    )
    assert result.policy.estimate == pytest.approx(2.5, abs=0.15)
    assert result.treat_all.estimate == pytest.approx(2.0, abs=0.15)
    assert result.treat_none.estimate == pytest.approx(1.5, abs=0.15)

    # Outcome regressions are correct; the propensity model omits x squared.
    propensity = 1 / (1 + np.exp(-(-0.2 + 0.8 * x + 0.6 * x**2)))
    treatment = rng.binomial(1, propensity)
    outcome = 0.5 * x + treatment * (-1.0 + 3.0 * positive) + rng.normal(size=n)
    correct_outcomes = pd.DataFrame(
        {"t": treatment, "y": outcome, "x": x, "positive": positive, "policy": policy}
    )
    result = cross_fitted_policy_value(
        correct_outcomes, "t", "y", ["x", "positive"], "policy", seed=9
    )
    assert result.policy.estimate == pytest.approx(1.0, abs=0.15)
    assert result.treat_all.estimate == pytest.approx(0.5, abs=0.15)
    assert result.treat_none.estimate == pytest.approx(0.0, abs=0.15)


def test_constant_policy_matches_corresponding_baseline_and_has_zero_lift() -> None:
    data = make_policy_data(2000).assign(always_treat=1, never_treat=0)
    always = cross_fitted_policy_value(
        data, "treatment", "outcome", ["x", "positive"], "always_treat", seed=7
    )
    never = cross_fitted_policy_value(
        data, "treatment", "outcome", ["x", "positive"], "never_treat", seed=7
    )

    assert always.policy.estimate == always.treat_all.estimate
    assert always.improvement_vs_treat_all.estimate == pytest.approx(0.0, abs=1e-12)
    assert never.policy.estimate == never.treat_none.estimate
    assert never.improvement_vs_treat_none.estimate == pytest.approx(0.0, abs=1e-12)


def test_policy_value_is_deterministic_for_fixed_seed() -> None:
    data = make_policy_data(1500)
    first = cross_fitted_policy_value(data, "treatment", "outcome", ["x", "positive"], "policy")
    second = cross_fitted_policy_value(data, "treatment", "outcome", ["x", "positive"], "policy")

    assert first.to_dict() == second.to_dict()


def test_grouped_policy_value_recovers_group_specific_policy_lifts() -> None:
    rng = np.random.default_rng(731)
    n = 5000
    group = np.where(np.arange(n) % 2 == 0, "A", "B")
    x = rng.normal(size=n)
    propensity = 1 / (1 + np.exp(-(-0.2 + 0.7 * x)))
    treatment = rng.binomial(1, propensity)
    policy = (x > 0).astype(int)
    effect = np.where(group == "A", 2.0, 5.0)
    outcome = 1.0 + 0.8 * x + treatment * effect + rng.normal(scale=1.0, size=n)
    data = pd.DataFrame(
        {
            "treatment": treatment,
            "outcome": outcome,
            "x": x,
            "policy": policy,
            "group": group,
        }
    )

    result = cross_fitted_policy_value_by_group(
        data,
        "treatment",
        "outcome",
        ["x"],
        "policy",
        "group",
        folds=5,
        seed=19,
    )
    groups = {item.group_value: item for item in result.groups}

    assert [item.group_value for item in result.groups] == ["A", "B"]
    assert [item.n for item in result.groups] == [2500, 2500]
    assert groups["A"].result.improvement_vs_treat_none.estimate == pytest.approx(1.0, abs=0.2)
    assert groups["B"].result.improvement_vs_treat_none.estimate == pytest.approx(2.5, abs=0.25)
    assert (
        result.overall.to_dict()
        == cross_fitted_policy_value(
            data, "treatment", "outcome", ["x"], "policy", folds=5, seed=19
        ).to_dict()
    )
    assert "not adjusted for multiple comparisons" in result.to_dict()["inference_note"]
    json.dumps(result.to_dict(), allow_nan=False)


def test_grouped_policy_value_rejects_groups_that_cannot_support_cross_fitting() -> None:
    data = make_policy_data(400)
    data["group"] = np.where(np.arange(len(data)) < 200, "supported", "control-only")
    data.loc[data["group"] == "control-only", "treatment"] = 0

    with pytest.raises(ValueError, match="Group 'control-only' cannot be evaluated"):
        cross_fitted_policy_value_by_group(
            data,
            "treatment",
            "outcome",
            ["x"],
            "policy",
            "group",
            folds=2,
        )


def test_grouped_policy_value_keeps_clusters_inside_each_group() -> None:
    data = make_policy_data(4000)
    data["cluster"] = np.repeat(np.arange(200), 20)
    data["region"] = np.where(data["cluster"] % 2 == 0, "east", "west")

    result = cross_fitted_policy_value_by_group(
        data,
        "treatment",
        "outcome",
        ["x"],
        "policy",
        "region",
        folds=5,
        seed=23,
        cluster="cluster",
    )

    assert len(result.groups) == 2
    assert {group.result.policy.diagnostics["n_clusters"] for group in result.groups} == {100}
    assert {group.result.policy.diagnostics["standard_error_type"] for group in result.groups} == {
        "cluster-robust CR1"
    }


def test_grouped_policy_value_serializes_datetime_group_values() -> None:
    data = make_policy_data(1000)
    data["group"] = pd.to_datetime(
        np.where(np.arange(len(data)) % 2 == 0, "2026-01-01", "2026-02-01")
    )

    result = cross_fitted_policy_value_by_group(
        data, "treatment", "outcome", ["x"], "policy", "group", folds=2
    )

    assert result.to_dict()["groups"][0]["group_value"] == "2026-01-01T00:00:00"
    json.dumps(result.to_dict(), allow_nan=False)


def test_grouped_policy_value_bonferroni_covers_all_reported_group_estimates() -> None:
    data = make_policy_data(2000)
    data["group"] = np.where(np.arange(len(data)) % 2 == 0, "A", "B")
    pointwise = cross_fitted_policy_value_by_group(
        data, "treatment", "outcome", ["x"], "policy", "group", folds=2, seed=17
    )
    adjusted = cross_fitted_policy_value_by_group(
        data,
        "treatment",
        "outcome",
        ["x"],
        "policy",
        "group",
        folds=2,
        seed=17,
        familywise_alpha=0.05,
    )

    assert adjusted.family_size == 10
    assert adjusted.to_dict()["interval_adjustment"] == "Bonferroni"
    assert adjusted.to_dict()["familywise_alpha"] == 0.05
    for default_group, adjusted_group in zip(pointwise.groups, adjusted.groups, strict=True):
        for field in PolicyValueResult.__dataclass_fields__:
            default_estimate = getattr(default_group.result, field)
            adjusted_estimate = getattr(adjusted_group.result, field)
            assert adjusted_estimate.estimate == default_estimate.estimate
            assert adjusted_estimate.se == default_estimate.se
            assert adjusted_estimate.ci_low <= default_estimate.ci_low
            assert adjusted_estimate.ci_high >= default_estimate.ci_high
    assert adjusted.overall.to_dict() == pointwise.overall.to_dict()
    json.dumps(adjusted.to_dict(), allow_nan=False)


def test_grouped_policy_value_bonferroni_uses_cluster_t_reference() -> None:
    data = make_policy_data(2000)
    data["cluster"] = np.arange(len(data))
    data["group"] = np.where(np.arange(len(data)) % 2 == 0, "A", "B")
    result = cross_fitted_policy_value_by_group(
        data,
        "treatment",
        "outcome",
        ["x"],
        "policy",
        "group",
        folds=2,
        seed=17,
        cluster="cluster",
        familywise_alpha=0.05,
    )

    estimate = result.groups[0].result.policy
    expected_critical = stats.t.ppf(1 - 0.05 / (2 * result.family_size), df=999)
    assert estimate.ci_high - estimate.estimate == pytest.approx(expected_critical * estimate.se)


def test_grouped_policy_value_rejects_alpha_that_produces_infinite_critical_value() -> None:
    data = make_policy_data(200)
    data["group"] = np.where(np.arange(len(data)) % 2 == 0, "A", "B")

    with pytest.raises(ValueError, match="too small for a finite interval adjustment"):
        cross_fitted_policy_value_by_group(
            data,
            "treatment",
            "outcome",
            ["x"],
            "policy",
            "group",
            folds=2,
            familywise_alpha=5e-324,
        )


@pytest.mark.parametrize(
    "alpha",
    [True, 0, 1, np.nan, np.inf, 10**10000],
    ids=["bool", "zero", "one", "nan", "inf", "huge"],
)
def test_grouped_policy_value_rejects_invalid_familywise_alpha(alpha: object) -> None:
    with pytest.raises(ValueError, match="familywise_alpha"):
        cross_fitted_policy_value_by_group(
            make_policy_data(200),
            "treatment",
            "outcome",
            ["x"],
            "policy",
            "group",
            folds=2,
            familywise_alpha=alpha,
        )


@pytest.mark.parametrize(
    ("group_values", "group_column", "covariates", "message"),
    [
        ([None, "A"], "group", ["x"], "Group values must not be missing"),
        (["A", "A"], "group", ["x"], "At least two observed groups are required"),
        (["A", "B"], "group", ["x", "group"], "group_column must be separate"),
    ],
)
def test_grouped_policy_value_validates_group_definition(
    group_values: list[str | None], group_column: str, covariates: list[str], message: str
) -> None:
    data = make_policy_data(200)
    data[group_column] = np.resize(np.asarray(group_values, dtype=object), len(data))
    with pytest.raises(ValueError, match=message):
        cross_fitted_policy_value_by_group(
            data, "treatment", "outcome", covariates, "policy", group_column, folds=2
        )


@pytest.mark.parametrize("policy_values", [[0, 1, 2, 0], [0, 1, np.nan, 0]])
def test_policy_requires_finite_binary_decisions(policy_values: list[float]) -> None:
    data = pd.DataFrame(
        {
            "t": [0, 0, 1, 1],
            "y": [1.0, 2.0, 3.0, 4.0],
            "rule": policy_values,
        }
    )
    with pytest.raises(ValueError, match="Missing values|Policy decisions must be binary"):
        cross_fitted_policy_value(data, "t", "y", [], "rule", folds=2)


def test_policy_value_rejects_policy_as_nuisance_covariate() -> None:
    data = make_policy_data(200)
    with pytest.raises(ValueError, match="model variables"):
        cross_fitted_policy_value(data, "treatment", "outcome", ["x", "policy"], "policy")


@pytest.mark.parametrize("folds", [True, 1, 0, 2.5])
def test_policy_value_validates_fold_count(folds: object) -> None:
    data = make_policy_data(200)
    with pytest.raises(ValueError, match="folds must be an integer"):
        cross_fitted_policy_value(data, "treatment", "outcome", ["x"], "policy", folds=folds)


def test_clustered_policy_uses_grouped_folds_and_cluster_robust_intervals() -> None:
    rng = np.random.default_rng(903)
    n_clusters = 240
    rows_per_cluster = 8
    cluster = np.repeat(np.arange(n_clusters), rows_per_cluster)
    cluster_x = rng.normal(size=n_clusters)
    treatment_by_cluster = rng.binomial(1, 0.5, size=n_clusters)
    treatment = np.repeat(treatment_by_cluster, rows_per_cluster)
    policy = np.ones(len(cluster), dtype=int)
    cluster_shock = rng.normal(0, 2.0, size=n_clusters)
    outcome = (
        1.0
        + 2.0 * treatment
        + np.repeat(cluster_shock, rows_per_cluster)
        + rng.normal(0, 0.4, size=len(cluster))
    )
    data = pd.DataFrame(
        {
            "cluster": cluster,
            "treatment": treatment,
            "outcome": outcome,
            "x": np.repeat(cluster_x, rows_per_cluster),
            "policy": policy,
        }
    )

    grouped = cross_fitted_policy_value(
        data, "treatment", "outcome", ["x"], "policy", folds=5, seed=19, cluster="cluster"
    )
    row_iid = cross_fitted_policy_value(
        data, "treatment", "outcome", ["x"], "policy", folds=5, seed=19
    )

    assert grouped.policy.estimate == pytest.approx(3.0, abs=0.25)
    assert grouped.treat_none.estimate == pytest.approx(1.0, abs=0.25)
    assert grouped.improvement_vs_treat_none.estimate == pytest.approx(2.0, abs=0.5)
    assert grouped.policy.se > row_iid.policy.se
    assert grouped.improvement_vs_treat_none.se > row_iid.improvement_vs_treat_none.se
    assert grouped.policy.diagnostics["cluster_column"] == "cluster"
    assert grouped.policy.diagnostics["n_clusters"] == n_clusters
    assert grouped.policy.diagnostics["standard_error_type"] == "cluster-robust CR1"


def test_clustered_fold_assignment_never_splits_a_cluster() -> None:
    cluster_ids = np.repeat(np.arange(12), 4)
    treatment = np.tile([0, 0, 1, 1], 12)
    folds = _clustered_policy_folds(treatment, cluster_ids, 12, folds=4, seed=6)

    for cluster_id in np.unique(cluster_ids):
        assert len(np.unique(folds[cluster_ids == cluster_id])) == 1
    assert set(np.unique(folds)) == {0, 1, 2, 3}


def test_clustered_policy_rejects_missing_or_model_cluster_ids() -> None:
    data = make_policy_data(400).assign(cluster=np.arange(400))
    missing_cluster = data.copy()
    missing_cluster.loc[0, "cluster"] = np.nan
    with pytest.raises(ValueError, match="Cluster identifiers must not be missing"):
        cross_fitted_policy_value(
            missing_cluster,
            "treatment",
            "outcome",
            ["x"],
            "policy",
            cluster="cluster",
        )
    with pytest.raises(ValueError, match="model variables"):
        cross_fitted_policy_value(
            data, "treatment", "outcome", ["x", "cluster"], "policy", cluster="cluster"
        )


def test_clustered_policy_requires_enough_clusters_and_treatment_clusters() -> None:
    data = make_policy_data(100).assign(cluster=np.repeat(np.arange(20), 5))
    with pytest.raises(ValueError, match="at least folds clusters"):
        cross_fitted_policy_value(
            data, "treatment", "outcome", ["x"], "policy", folds=21, cluster="cluster"
        )
    data["cluster"] = np.tile(np.arange(4), 25)
    data["treatment"] = (data["cluster"] >= 2).astype(int)
    with pytest.raises(
        ValueError, match="Each treatment group must occur in at least folds clusters"
    ):
        cross_fitted_policy_value(
            data, "treatment", "outcome", ["x"], "policy", folds=3, cluster="cluster"
        )
