import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.sandbox.regression.gmm import IV2SLS

from dsal.causal import estimators as E


@pytest.fixture(scope="module")
def cross() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=n)
    t = rng.binomial(1, 1 / (1 + np.exp(-x)))
    y = 2.0 * t + 3 * x + rng.normal(size=n)
    return pd.DataFrame({"t": t, "x": x, "y": y})


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    units, periods = 60, 6
    unit = np.repeat(np.arange(units), periods)
    time = np.tile(np.arange(periods), units)
    g = (unit < 25).astype(int)
    d = g * (time >= 3)
    y = rng.normal(size=units)[unit] * 5 + time + 4.0 * d + rng.normal(size=len(unit))
    return pd.DataFrame({"u": unit, "p": time, "d": d, "y": y})


def test_naive_difference_is_welch_mean_difference(cross):
    e = E.naive_difference(cross, "t", "y")
    y1, y0 = cross.y[cross.t == 1], cross.y[cross.t == 0]
    assert e.estimate == pytest.approx(y1.mean() - y0.mean())
    assert e.se == pytest.approx(np.sqrt(y1.var() / len(y1) + y0.var() / len(y0)))
    assert e.ci_low == pytest.approx(e.estimate - E.Z95 * e.se)


def test_regression_adjustment_matches_statsmodels_hc1(cross):
    e = E.regression_adjustment(cross, "t", "y", ["x"])
    ref = smf.ols("y ~ t + x", cross).fit(cov_type="HC1")
    assert e.estimate == pytest.approx(ref.params["t"])
    assert e.se == pytest.approx(ref.bse["t"])
    assert abs(e.estimate - 2.0) < 3 * e.se


def test_ols_ovb_sensitivity_recovers_full_model_when_given_true_partial_r2s():
    rng = np.random.default_rng(502)
    n = 6000
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    treatment = rng.binomial(1, 1 / (1 + np.exp(-(-0.2 + 0.7 * x + 0.9 * z))))
    outcome = 2.0 * treatment + 1.5 * x + 4.0 * z + rng.normal(size=n)
    df = pd.DataFrame({"t": treatment, "x": x, "z": z, "y": outcome})

    sensitivity = E.ols_ovb_sensitivity(df, "t", "y", ["x"])
    restricted = smf.ols("y ~ t + x", data=df).fit()
    full = smf.ols("y ~ t + x + z", data=df).fit()
    treatment_reduced = smf.ols("t ~ x", data=df).fit()
    treatment_full = smf.ols("t ~ x + z", data=df).fit()
    outcome_reduced = smf.ols("y ~ t + x", data=df).fit()
    outcome_full = smf.ols("y ~ t + x + z", data=df).fit()
    r2_treatment = (treatment_reduced.ssr - treatment_full.ssr) / treatment_reduced.ssr
    r2_outcome = (outcome_reduced.ssr - outcome_full.ssr) / outcome_reduced.ssr

    adjusted = E.ols_ovb_sensitivity(
        df, "t", "y", ["x"], r2_treatment=r2_treatment, r2_outcome=r2_outcome
    )["hypothetical_confounded_result"]

    assert adjusted["adjusted_estimate"] == pytest.approx(full.params["t"], abs=1e-9)
    assert adjusted["adjusted_se"] == pytest.approx(full.bse["t"], abs=1e-9)
    assert adjusted["adjusted_ci_low"] == pytest.approx(full.conf_int().loc["t", 0], abs=1e-9)
    assert adjusted["adjusted_ci_high"] == pytest.approx(full.conf_int().loc["t", 1], abs=1e-9)
    residual_df = int(restricted.df_resid)
    critical_t = abs(stats.t.ppf(0.025, residual_df - 1))
    adjustment_se_factor = np.sqrt(residual_df / (residual_df - 1))
    assert sensitivity["robustness_value_to_zero"] == pytest.approx(
        0.5
        * (
            np.sqrt(
                (abs(restricted.tvalues["t"]) / np.sqrt(residual_df)) ** 4
                + 4 * (abs(restricted.tvalues["t"]) / np.sqrt(residual_df)) ** 2
            )
            - (abs(restricted.tvalues["t"]) / np.sqrt(residual_df)) ** 2
        )
    )
    low, high = 0.0, 1.0 - 1e-12
    for _ in range(60):
        middle = (low + high) / 2
        bias = restricted.bse["t"] * np.sqrt(residual_df * middle**2 / (1 - middle))
        adjusted_estimate = restricted.params["t"] - bias
        adjusted_se = restricted.bse["t"] * adjustment_se_factor
        if adjusted_estimate <= critical_t * adjusted_se:
            high = middle
        else:
            low = middle
    assert sensitivity["robustness_value_to_lose_significance"] == pytest.approx(high)
    assert set(sensitivity["benchmark_partial_r2_treatment"]) == {"x"}
    assert set(sensitivity["benchmark_partial_r2_outcome"]) == {"x"}


def test_ols_ovb_sensitivity_requires_valid_inputs(cross):
    with pytest.raises(ValueError, match="supplied together"):
        E.ols_ovb_sensitivity(cross, "t", "y", ["x"], r2_treatment=0.1)
    for value in (-0.1, 1.0, np.nan, np.inf, "bad"):
        with pytest.raises(ValueError, match="r2_treatment"):
            E.ols_ovb_sensitivity(cross, "t", "y", ["x"], r2_treatment=value, r2_outcome=0.1)
    with pytest.raises(ValueError, match="alpha"):
        E.ols_ovb_sensitivity(cross, "t", "y", ["x"], alpha=1.0)
    with pytest.raises(ValueError, match="At least two residual degrees"):
        E.ols_ovb_sensitivity(pd.DataFrame({"t": [0, 0, 1], "y": [1, 2, 3]}), "t", "y", [])
    collinear = cross.assign(x_copy=2 * cross["x"])
    with pytest.raises(ValueError, match="rank-deficient"):
        E.ols_ovb_sensitivity(collinear, "t", "y", ["x", "x_copy"])


def test_ipw_recovers_effect_and_improves_balance(cross):
    e = E.ipw(cross, "t", "y", ["x"])
    assert abs(e.estimate - 2.0) < 3 * e.se
    assert e.diagnostics["max_abs_smd_after"] < 0.1 < e.diagnostics["max_abs_smd_before"]
    assert E.ipw(cross, "t", "y", []).estimate == pytest.approx(
        E.naive_difference(cross, "t", "y").estimate
    )
    assert e.diagnostics["max_weight"] >= 1.0
    assert e.diagnostics["weight_cv"] >= 0.0
    simple = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 2.0, 1.0, 3.0]})
    diagnostics = E.overlap(simple, "t", [])
    assert diagnostics["max_weight"] == pytest.approx(2.0)
    assert diagnostics["weight_cv"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("call", "invalid_covariates"),
    [
        (lambda df, covariates: E.regression_adjustment(df, "t", "y", covariates), ["t"]),
        (lambda df, covariates: E.regression_adjustment(df, "t", "y", covariates), ["y"]),
        (lambda df, covariates: E.propensity_scores(df, "t", covariates), ["t"]),
        (lambda df, covariates: E.balance(df, "t", covariates), ["t"]),
        (lambda df, covariates: E.first_stage(df, "t", "z", covariates), ["t"]),
        (lambda df, covariates: E.first_stage(df, "t", "z", covariates), ["z"]),
        (lambda df, covariates: E.two_sls(df, "t", "y", "z", covariates), ["t"]),
        (lambda df, covariates: E.two_sls(df, "t", "y", "z", covariates), ["y"]),
        (lambda df, covariates: E.two_sls(df, "t", "y", "z", covariates), ["z"]),
    ],
)
def test_estimators_reject_covariate_leakage(cross, call, invalid_covariates):
    df = cross.assign(z=np.arange(len(cross)) % 2)

    with pytest.raises(ValueError, match="Covariates must not include model variables"):
        call(df, invalid_covariates)


@pytest.mark.parametrize(
    "call",
    [
        lambda df, covariates: E.regression_adjustment(df, "t", "y", covariates),
        lambda df, covariates: E.propensity_scores(df, "t", covariates),
        lambda df, covariates: E.balance(df, "t", covariates),
        lambda df, covariates: E.first_stage(df, "t", "z", covariates),
        lambda df, covariates: E.two_sls(df, "t", "y", "z", covariates),
    ],
)
def test_estimators_reject_duplicate_covariates(cross, call):
    df = cross.assign(z=np.arange(len(cross)) % 2)

    with pytest.raises(ValueError, match="Covariates must not contain duplicates"):
        call(df, ["x", "x"])


def test_estimators_reject_empty_covariate_names(cross):
    with pytest.raises(ValueError, match="Covariate names must be non-empty strings"):
        E.propensity_scores(cross, "t", [""])


def test_cross_fitted_aipw_recovers_effect_and_is_reproducible():
    rng = np.random.default_rng(210)
    n = 3000
    x = rng.normal(size=n)
    t = rng.binomial(1, 1 / (1 + np.exp(-(-0.2 + x))))
    y = 2.5 * t + 1.4 * x + rng.normal(size=n)
    df = pd.DataFrame({"t": t, "x": x, "y": y})

    result = E.cross_fitted_aipw(df, "t", "y", ["x"])
    repeated = E.cross_fitted_aipw(df, "t", "y", ["x"])

    assert result.estimate == pytest.approx(repeated.estimate)
    assert result.se == pytest.approx(repeated.se)
    assert abs(result.estimate - 2.5) < 0.15
    assert result.ci_low == pytest.approx(result.estimate - E.Z95 * result.se)
    assert result.diagnostics["folds"] == 5
    assert result.diagnostics["seed"] == 0
    assert result.diagnostics["max_abs_smd_after"] < 0.1
    assert result.diagnostics["clusters_with_treated_rows"] is None
    assert result.diagnostics["clusters_with_control_rows"] is None


def test_cross_fitted_aipw_is_robust_when_outcome_model_is_correct():
    rng = np.random.default_rng(211)
    n = 5000
    x = rng.normal(size=n)
    probability = 1 / (1 + np.exp(-(-0.2 + 0.8 * x + 0.8 * x**2)))
    t = rng.binomial(1, probability)
    y = 3.0 * t + 2.0 * x + rng.normal(size=n)
    df = pd.DataFrame({"t": t, "x": x, "y": y})

    result = E.cross_fitted_aipw(df, "t", "y", ["x"])

    assert abs(result.estimate - 3.0) < 0.2


def test_cross_fitted_aipw_is_robust_when_propensity_model_is_correct():
    rng = np.random.default_rng(212)
    n = 5000
    x = rng.normal(size=n)
    probability = 1 / (1 + np.exp(-(-0.2 + 0.7 * x)))
    t = rng.binomial(1, probability)
    y = 4.0 * t + 1.5 * x + 3.0 * x**2 + rng.normal(size=n)
    df = pd.DataFrame({"t": t, "x": x, "y": y})

    result = E.cross_fitted_aipw(df, "t", "y", ["x"])

    assert abs(result.estimate - 4.0) < 0.4
    assert result.ci_low <= 4.0 <= result.ci_high


def test_clustered_cross_fitted_aipw_uses_cluster_robust_inference():
    rng = np.random.default_rng(903)
    n_clusters = 240
    rows_per_cluster = 8
    cluster = np.repeat(np.arange(n_clusters), rows_per_cluster)
    x_by_cluster = rng.normal(size=n_clusters)
    treatment_by_cluster = rng.binomial(1, 0.5, size=n_clusters)
    treatment = np.repeat(treatment_by_cluster, rows_per_cluster)
    cluster_shock = rng.normal(0, 2.0, size=n_clusters)
    outcome = (
        1.0
        + 2.5 * treatment
        + 1.4 * np.repeat(x_by_cluster, rows_per_cluster)
        + np.repeat(cluster_shock, rows_per_cluster)
        + rng.normal(0, 0.4, size=len(cluster))
    )
    data = pd.DataFrame(
        {
            "cluster": cluster,
            "treatment": treatment,
            "outcome": outcome,
            "x": np.repeat(x_by_cluster, rows_per_cluster),
        }
    )

    clustered = E.cross_fitted_aipw(data, "treatment", "outcome", ["x"], seed=19, cluster="cluster")
    row_iid = E.cross_fitted_aipw(data, "treatment", "outcome", ["x"], seed=19)

    assert clustered.ci_low <= 2.5 <= clustered.ci_high
    assert clustered.se > row_iid.se
    assert clustered.diagnostics["cluster_column"] == "cluster"
    assert clustered.diagnostics["n_clusters"] == n_clusters
    assert (
        clustered.diagnostics["clusters_with_treated_rows"]
        == np.unique(cluster[treatment == 1]).size
    )
    assert (
        clustered.diagnostics["clusters_with_control_rows"]
        == np.unique(cluster[treatment == 0]).size
    )
    assert clustered.diagnostics["standard_error_type"] == "cluster-robust CR1"
    critical = stats.t.ppf(0.975, df=n_clusters - 1)
    assert clustered.ci_low == pytest.approx(clustered.estimate - critical * clustered.se)
    assert clustered.ci_high == pytest.approx(clustered.estimate + critical * clustered.se)


def test_clustered_cross_fitted_aipw_validates_cluster_inputs():
    rng = np.random.default_rng(904)
    n_clusters = 40
    cluster = np.repeat(np.arange(n_clusters), 4)
    treatment = np.repeat(np.tile([0, 1], n_clusters // 2), 4)
    data = pd.DataFrame(
        {
            "cluster": cluster,
            "treatment": treatment,
            "outcome": rng.normal(size=len(cluster)) + treatment,
            "x": rng.normal(size=len(cluster)),
        }
    )

    with pytest.raises(ValueError, match="Cluster identifiers must not be missing"):
        missing_cluster = data.assign(cluster=data["cluster"].astype(float))
        missing_cluster.loc[0, "cluster"] = np.nan
        E.cross_fitted_aipw(missing_cluster, "treatment", "outcome", ["x"], cluster="cluster")
    with pytest.raises(ValueError, match="model variables"):
        E.cross_fitted_aipw(data, "treatment", "outcome", ["x", "cluster"], cluster="cluster")
    with pytest.raises(ValueError, match="separate from treatment and outcome"):
        E.cross_fitted_aipw(data, "treatment", "outcome", ["x"], cluster="treatment")
    with pytest.raises(ValueError, match="at least folds clusters"):
        E.cross_fitted_aipw(data, "treatment", "outcome", ["x"], folds=41, cluster="cluster")


@pytest.mark.parametrize("folds", [1, 0, -2, True, 2.5])
def test_cross_fitted_aipw_rejects_invalid_fold_counts(cross, folds):
    with pytest.raises(ValueError, match="folds must be"):
        E.cross_fitted_aipw(cross, "t", "y", ["x"], folds=folds)


def test_cross_fitted_aipw_rejects_too_few_observations_per_treatment_group():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 1.0, 2.0, 3.0], "y": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="one observation per fold"):
        E.cross_fitted_aipw(df, "t", "y", ["x"], folds=3)


@pytest.mark.parametrize("seed", [-1, True, 2.5])
def test_cross_fitted_aipw_rejects_invalid_seed(cross, seed):
    with pytest.raises(ValueError, match="seed must be"):
        E.cross_fitted_aipw(cross, "t", "y", ["x"], seed=seed)


def test_weighted_balance_uses_weighted_within_group_variance():
    df = pd.DataFrame({"t": [0, 0, 0, 1, 1, 1], "x": [0, 1, 10, 1, 2, 3]})
    weights = np.array([1.0, 1.0, 0.1, 1.0, 1.0, 1.0])
    result = E.balance(df, "t", ["x"], weights)
    x0, w0 = df.x.to_numpy()[:3], weights[:3]
    x1, w1 = df.x.to_numpy()[3:], weights[3:]
    mean0 = np.average(x0, weights=w0)
    mean1 = np.average(x1, weights=w1)
    var0 = np.average((x0 - mean0) ** 2, weights=w0) / (1 - np.sum(w0**2) / np.sum(w0) ** 2)
    var1 = np.average((x1 - mean1) ** 2, weights=w1) / (1 - np.sum(w1**2) / np.sum(w1) ** 2)
    expected = (mean1 - mean0) / np.sqrt((var0 + var1) / 2)
    assert result["x"] == pytest.approx(expected)
    assert result["x"] == pytest.approx(E.balance(df, "t", ["x"], weights * 10)["x"])


@pytest.mark.parametrize(
    "clip", [0, -0.1, 0.5, 1, float("inf"), float("nan"), np.nextafter(0.0, 1.0)]
)
def test_ipw_rejects_invalid_clip(cross, clip):
    with pytest.raises(ValueError, match="clip must be"):
        E.ipw(cross, "t", "y", ["x"], clip=clip)


@pytest.mark.parametrize(
    "clip", [0, -0.1, 0.5, 1, float("inf"), float("nan"), np.nextafter(0.0, 1.0)]
)
def test_overlap_rejects_invalid_or_unrepresentable_clip(cross, clip):
    with pytest.raises(ValueError, match="clip must be"):
        E.overlap(cross, "t", ["x"], clip=clip)


def test_overlap_extreme_share_uses_unclipped_propensities(monkeypatch):
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 1.0, 2.0, 3.0]})
    raw = np.array([0.001, 0.2, 0.96, 0.999])
    monkeypatch.setattr(E, "propensity_scores", lambda *_: raw)

    result = E.overlap(df, "t", ["x"], clip=0.01)

    assert result["share_extreme_propensity"] == pytest.approx(0.75)
    assert result["propensity_treated"]["q00"] == pytest.approx(0.96)
    assert result["max_weight"] == pytest.approx(1.25)


def test_overlap_accepts_representable_clip_near_one_half(cross):
    clip = np.nextafter(0.5, 0.0)
    result = E.overlap(cross, "t", ["x"], clip=clip)
    assert np.isfinite(result["max_weight"])
    assert np.isfinite(result["weight_cv"])


def test_balance_rejects_malformed_weights():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 1.0, 2.0, 3.0]})
    for weights in (
        np.ones(3),
        np.array([1.0, np.nan, 1.0, 1.0]),
        np.array([-1.0, 1.0, 1.0, 1.0]),
        np.array([[1.0, 1.0], [1.0, 1.0]]),
    ):
        with pytest.raises(ValueError, match="weights must be"):
            E.balance(df, "t", ["x"], weights)


def test_balance_rejects_missing_covariate_values_before_weight_alignment():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, np.nan, 2.0, 3.0]})
    with pytest.raises(ValueError, match="Missing values are not supported"):
        E.balance(df, "t", ["x"], np.array([1.0, 0.5, 1.0, 0.5]))


def test_balance_rejects_zero_total_weight_in_either_treatment_group():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 1.0, 2.0, 3.0]})
    for weights in (np.array([0.0, 0.0, 1.0, 1.0]), np.array([1.0, 1.0, 0.0, 0.0])):
        with pytest.raises(ValueError, match="positive finite mass in each treatment group"):
            E.balance(df, "t", ["x"], weights)


def test_balance_returns_none_when_weighted_variance_is_zero():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 1.0, 2.0, 3.0]})
    assert E.balance(df, "t", ["x"], np.array([1.0, 0.0, 1.0, 0.0]))["x"] is None


def test_balance_returns_none_when_weights_leave_one_effective_observation():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 2.0, 1.0, 3.0]})
    assert E.balance(df, "t", ["x"], np.array([1.0, 0.0, 1.0, 0.0]))["x"] is None


def test_balance_rejects_weight_ratios_that_underflow_within_a_group():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 2.0, 1.0, 3.0]})
    weights = np.array([1e308, 1e-320, 1.0, 1.0])
    with pytest.raises(ValueError, match="weight range exceeds floating-point precision"):
        E.balance(df, "t", ["x"], weights)


def test_balance_rescales_large_finite_weights_without_changing_smd():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 2.0, 1.0, 3.0]})
    weights = np.full(4, 1e308)
    assert E.balance(df, "t", ["x"], weights)["x"] == pytest.approx(E.balance(df, "t", ["x"])["x"])


def test_did_matches_two_way_fe_with_clustered_se(panel):
    e = E.did(panel, "u", "p", "d", "y")
    ref = smf.ols("y ~ d + C(u) + C(p)", panel).fit(
        cov_type="cluster", cov_kwds={"groups": panel.u}
    )
    assert e.estimate == pytest.approx(ref.params["d"])
    assert e.se == pytest.approx(ref.bse["d"])
    assert e.diagnostics["n_treated_units"] == 25
    assert e.diagnostics["first_treated_period"] == 3


def test_event_study_pretrend_wald_matches_statsmodels(panel):
    es = E.event_study(panel, "u", "p", "d", "y")
    assert es.reference_period == 2
    assert [c["period"] for c in es.coefficients if c["pre"]] == [0, 1]
    df = panel.assign(g=(panel.u < 25).astype(int))
    for p in (0, 1, 3, 4, 5):
        df[f"g{p}"] = df.g * (df.p == p)
    ref = smf.ols("y ~ g0 + g1 + g3 + g4 + g5 + C(u) + C(p)", df).fit(
        cov_type="cluster", cov_kwds={"groups": df.u}
    )
    wald = ref.wald_test("g0 = 0, g1 = 0", use_f=True, scalar=True)
    assert es.pretrend_f == pytest.approx(float(wald.statistic))
    assert es.pretrend_p > 0.01
    inputs = es.honest_did_inputs()
    names = ["g0", "g1", "g3", "g4", "g5"]
    assert inputs["betahat"] == pytest.approx(ref.params[names].to_numpy())
    assert inputs["sigma"] == pytest.approx(ref.cov_params().loc[names, names].to_numpy())
    assert inputs["num_pre_periods"] == 2
    assert inputs["num_post_periods"] == 3
    assert inputs["coefficient_periods"] == [0, 1, 3, 4, 5]
    assert "honest_did_inputs" not in es.to_dict()
    assert es.to_dict(include_honest_did=True)["honest_did_inputs"] == inputs


def test_event_study_orders_numeric_string_periods_numerically():
    periods = ("1", "2", "3", "10", "11", "12")
    rows = []
    for unit in range(24):
        treated = unit < 12
        for index, period in enumerate(periods):
            treatment = int(treated and index >= 3)
            rows.append(
                {
                    "unit": unit,
                    "period": period,
                    "treatment": treatment,
                    "outcome": unit * 0.1 + index + 3 * treatment,
                }
            )

    result = E.event_study(pd.DataFrame(rows), "unit", "period", "treatment", "outcome")

    assert result.first_treated_period == "10"
    assert result.reference_period == "3"
    assert [item["period"] for item in result.coefficients] == ["1", "2", "10", "11", "12"]
    assert [item["period"] for item in result.coefficients if item["pre"]] == ["1", "2"]
    output = result.to_dict(include_honest_did=True)
    assert "honest_did_inputs" not in output
    assert "equally spaced" in output["honest_did_inputs_unavailable"]


def test_event_study_rejects_staggered_adoption(panel):
    stag = panel.copy()
    stag.loc[(stag.u == 0) & (stag.p == 2), "d"] = 1
    with pytest.raises(ValueError, match="Staggered"):
        E.event_study(stag, "u", "p", "d", "y")


def test_event_study_rejects_treatment_reversal(panel):
    reversed_treatment = panel.copy()
    reversed_treatment.loc[(reversed_treatment.u == 0) & (reversed_treatment.p == 4), "d"] = 0

    with pytest.raises(ValueError, match="absorbing"):
        E.event_study(reversed_treatment, "u", "p", "d", "y")


def test_two_sls_matches_wald_estimator_and_sandbox():
    rng = np.random.default_rng(2)
    n = 5000
    u, z, w = rng.normal(size=n), rng.binomial(1, 0.5, n), rng.normal(size=n)
    t = (rng.uniform(size=n) < np.clip(0.3 + 0.4 * z + 0.15 * u, 0, 1)).astype(int)
    y = 3.0 * t + 4 * u + w + rng.normal(size=n)
    df = pd.DataFrame({"t": t, "z": z, "w": w, "y": y})
    e = E.two_sls(df, "t", "y", "z", [])
    wald = (y[z == 1].mean() - y[z == 0].mean()) / (t[z == 1].mean() - t[z == 0].mean())
    assert e.estimate == pytest.approx(wald)
    with_w = E.two_sls(df, "t", "y", "z", ["w"])
    exog = sm.add_constant(df[["t", "w"]])
    ref = IV2SLS(df.y, exog, sm.add_constant(df[["z", "w"]])).fit()
    assert with_w.estimate == pytest.approx(ref.params["t"])
    assert with_w.se == pytest.approx(ref.bse["t"], rel=0.1)
    assert with_w.diagnostics["first_stage_f"] > 100
    assert with_w.diagnostics["ols_estimate"] > with_w.estimate + 2


def test_first_stage_f_is_squared_robust_t():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"z": rng.binomial(1, 0.5, 1000)})
    df["t"] = (rng.uniform(size=1000) < 0.3 + 0.2 * df.z).astype(int)
    fs = E.first_stage(df, "t", "z", [])
    ref = smf.ols("t ~ z", df).fit(cov_type="HC1")
    assert fs["f_stat"] == pytest.approx(ref.tvalues["z"] ** 2)
    assert 0 < fs["partial_r2"] < 1


def test_bad_inputs_raise():
    df = pd.DataFrame({"t": [0, 1, 2], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="0/1"):
        E.naive_difference(df, "t", "y")
    with pytest.raises(KeyError):
        E.regression_adjustment(df.assign(t=[0, 1, 1]), "t", "y", ["nope"])


def test_naive_difference_rejects_single_observation_in_either_group():
    treated_singleton = pd.DataFrame({"t": [0, 0, 1], "y": [1.0, 3.0, 5.0]})
    control_singleton = pd.DataFrame({"t": [0, 1, 1], "y": [1.0, 3.0, 5.0]})

    for df in (treated_singleton, control_singleton):
        with pytest.raises(ValueError, match="two observations per treatment group"):
            E.naive_difference(df, "t", "y")


def test_binary_treatment_rejects_empty_input():
    empty = pd.DataFrame({"t": pd.Series(dtype=float), "y": pd.Series(dtype=float)})
    with pytest.raises(ValueError, match="At least one observation"):
        E.naive_difference(empty, "t", "y")


def test_balance_rejects_singleton_group_when_covariates_are_present():
    df = pd.DataFrame({"t": [0, 0, 1], "x": [1.0, 3.0, 5.0]})
    with pytest.raises(ValueError, match="two observations per treatment group"):
        E.balance(df, "t", ["x"])


@pytest.mark.parametrize("infinite", [float("inf"), float("-inf")])
def test_estimators_reject_infinite_numeric_inputs(infinite):
    df = pd.DataFrame({"t": [0, 1, 0, 1], "x": [0.0, 1.0, -1.0, 2.0], "y": [1.0, 2.0, 0.0, 3.0]})
    df.loc[0, "y"] = infinite

    with pytest.raises(ValueError, match="finite numeric values"):
        E.naive_difference(df, "t", "y")


def test_balance_reports_undefined_smd_for_zero_variance_with_different_means():
    separated = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 0.0, 1.0, 1.0]})
    identical = pd.DataFrame({"t": [0, 0, 1, 1], "x": [1.0, 1.0, 1.0, 1.0]})

    assert E.balance(separated, "t", ["x"])["x"] is None
    assert E.balance(identical, "t", ["x"])["x"] == 0.0
