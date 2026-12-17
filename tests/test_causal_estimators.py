import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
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


def test_ipw_recovers_effect_and_improves_balance(cross):
    e = E.ipw(cross, "t", "y", ["x"])
    assert abs(e.estimate - 2.0) < 3 * e.se
    assert e.diagnostics["max_abs_smd_after"] < 0.1 < e.diagnostics["max_abs_smd_before"]
    assert E.ipw(cross, "t", "y", []).estimate == pytest.approx(
        E.naive_difference(cross, "t", "y").estimate
    )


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


def test_event_study_rejects_staggered_adoption(panel):
    stag = panel.copy()
    stag.loc[(stag.u == 0) & (stag.p == 2), "d"] = 1
    with pytest.raises(ValueError, match="Staggered"):
        E.event_study(stag, "u", "p", "d", "y")


@pytest.mark.parametrize(
    "estimate",
    [
        lambda df: E.did(df, "u", "p", "d", "y"),
        lambda df: E.did(df, "u", "p", "d", "y", allow_staggered=True),
        lambda df: E.event_study(df, "u", "p", "d", "y"),
    ],
)
def test_adoption_estimators_reject_treatment_that_switches_off(panel, estimate):
    switches_off = panel.copy()
    switches_off.loc[(switches_off.u == 0) & (switches_off.p == 4), "d"] = 0

    with pytest.raises(ValueError, match="stay on once a unit adopts"):
        estimate(switches_off)


def test_adoption_estimators_reject_duplicate_unit_period_rows(panel):
    duplicate = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="once per period"):
        E.did(duplicate, "u", "p", "d", "y")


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


def test_balance_does_not_report_perfect_balance_when_group_means_differ_and_scale_is_zero():
    separated = pd.DataFrame({"t": [0, 0, 1, 1], "x": [0.0, 0.0, 1.0, 1.0]})
    identical = pd.DataFrame({"t": [0, 0, 1, 1], "x": [2.0, 2.0, 2.0, 2.0]})

    assert E.balance(separated, "t", ["x"])["x"] == float("inf")
    assert E.balance(identical, "t", ["x"])["x"] == 0.0


@pytest.mark.parametrize("infinite", [float("inf"), float("-inf")])
def test_estimators_reject_infinite_numeric_inputs(infinite):
    df = pd.DataFrame({"t": [0, 1, 0, 1], "x": [0.0, 1.0, -1.0, 2.0], "y": [1.0, 2.0, 0.0, 3.0]})
    df.loc[0, "y"] = infinite

    with pytest.raises(ValueError, match="finite numeric values"):
        E.naive_difference(df, "t", "y")
