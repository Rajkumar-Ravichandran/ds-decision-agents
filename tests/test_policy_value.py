import numpy as np
import pandas as pd
import pytest

from dsal.causal.estimators import cross_fitted_policy_value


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
