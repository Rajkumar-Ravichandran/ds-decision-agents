"""Deterministic estimators and diagnostics for the causal agent.

Every function returns numbers (estimate, standard error, interval, diagnostics), never a verdict:
deciding whether an assumption holds is the agent's job, and grading that decision is the
evaluator's. Intervals are normal-approximation 95% intervals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

Z95 = float(stats.norm.ppf(0.975))


@dataclass
class Estimate:
    method: str
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _round(asdict(self))


@dataclass
class EventStudy:
    reference_period: Any
    first_treated_period: Any
    coefficients: list[dict[str, Any]]
    pretrend_f: float
    pretrend_p: float
    pretrend_df: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return _round(asdict(self))


def _round(x: Any, digits: int = 4) -> Any:
    if isinstance(x, float):
        return round(x, digits) if np.isfinite(x) else x
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_round(v, digits) for v in x]
    return x


def _py(x: Any) -> Any:
    return x.item() if isinstance(x, np.generic) else x


def _interval(est: float, se: float) -> tuple[float, float]:
    return est - Z95 * se, est + Z95 * se


def _numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Unknown columns: {missing}")
    out = df[cols].astype(float)
    if out.isna().any().any():
        raise ValueError("Missing values are not supported")
    return out


def _binary(df: pd.DataFrame, col: str) -> np.ndarray:
    t = _numeric(df, [col])[col].to_numpy()
    if not np.isin(t, [0.0, 1.0]).all():
        raise ValueError(f"{col} must be a 0/1 treatment indicator")
    if t.min() == t.max():
        raise ValueError(f"{col} has no variation")
    return t


def naive_difference(df: pd.DataFrame, treatment: str, outcome: str) -> Estimate:
    t = _binary(df, treatment)
    y = _numeric(df, [outcome])[outcome].to_numpy()
    y1, y0 = y[t == 1], y[t == 0]
    est = float(y1.mean() - y0.mean())
    se = float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))
    lo, hi = _interval(est, se)
    return Estimate(
        "difference_in_means",
        est,
        se,
        lo,
        hi,
        len(y),
        {
            "n_treated": int(len(y1)),
            "n_control": int(len(y0)),
            "mean_treated": float(y1.mean()),
            "mean_control": float(y0.mean()),
        },
    )


def regression_adjustment(
    df: pd.DataFrame, treatment: str, outcome: str, covariates: list[str]
) -> Estimate:
    """OLS of outcome on treatment and covariates with HC1 robust standard errors."""
    _binary(df, treatment)
    X = sm.add_constant(_numeric(df, [treatment, *covariates]), has_constant="add")
    y = _numeric(df, [outcome])[outcome]
    res = sm.OLS(y, X).fit(cov_type="HC1")
    est, se = float(res.params[treatment]), float(res.bse[treatment])
    lo, hi = _interval(est, se)
    return Estimate(
        "regression_adjustment",
        est,
        se,
        lo,
        hi,
        int(res.nobs),
        {"covariates": list(covariates), "r2": float(res.rsquared)},
    )


def propensity_scores(df: pd.DataFrame, treatment: str, covariates: list[str]) -> np.ndarray:
    t = _binary(df, treatment)
    if not covariates:
        return np.full(len(t), t.mean())
    X = sm.add_constant(_numeric(df, covariates), has_constant="add")
    res = sm.Logit(t, X).fit(disp=0, maxiter=200)
    return np.asarray(res.predict(X), dtype=float)


def _weighted_mean_var(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    m = float(np.average(x, weights=w))
    return m, float(np.average((x - m) ** 2, weights=w))


def balance(
    df: pd.DataFrame, treatment: str, covariates: list[str], weights: np.ndarray | None = None
) -> dict[str, float]:
    """Standardized mean difference per covariate; the scale uses unweighted group variances."""
    t = _binary(df, treatment)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=float)
    out = {}
    for c in covariates:
        x = _numeric(df, [c])[c].to_numpy()
        scale = np.sqrt((x[t == 1].var(ddof=1) + x[t == 0].var(ddof=1)) / 2)
        m1, _ = _weighted_mean_var(x[t == 1], w[t == 1])
        m0, _ = _weighted_mean_var(x[t == 0], w[t == 0])
        out[c] = float((m1 - m0) / scale) if scale > 0 else 0.0
    return out


def overlap(
    df: pd.DataFrame, treatment: str, covariates: list[str], clip: float = 0.01
) -> dict[str, Any]:
    """Propensity distribution by group, effective sample sizes, and balance before/after IPW."""
    t = _binary(df, treatment)
    e = np.clip(propensity_scores(df, treatment, covariates), clip, 1 - clip)
    w = np.where(t == 1, 1 / e, 1 / (1 - e))

    def ess(v: np.ndarray) -> float:
        return float(v.sum() ** 2 / (v**2).sum())

    def quantiles(v: np.ndarray) -> dict[str, float]:
        return {f"q{int(q * 100):02d}": float(np.quantile(v, q)) for q in (0, 0.05, 0.5, 0.95, 1)}

    before = balance(df, treatment, covariates)
    after = balance(df, treatment, covariates, w)
    return {
        "propensity_treated": quantiles(e[t == 1]),
        "propensity_control": quantiles(e[t == 0]),
        "share_extreme_propensity": float(((e < 0.05) | (e > 0.95)).mean()),
        "ess_treated": ess(w[t == 1]),
        "ess_control": ess(w[t == 0]),
        "smd_before": before,
        "smd_after": after,
        "max_abs_smd_before": max((abs(v) for v in before.values()), default=0.0),
        "max_abs_smd_after": max((abs(v) for v in after.values()), default=0.0),
    }


def ipw(
    df: pd.DataFrame, treatment: str, outcome: str, covariates: list[str], clip: float = 0.01
) -> Estimate:
    """Normalized (Hajek) inverse-propensity-weighted ATE from a logistic propensity model.

    The SE comes from weighted least squares with HC1 and ignores propensity estimation error,
    which is usually conservative for the ATE.
    """
    t = _binary(df, treatment)
    y = _numeric(df, [outcome])[outcome].to_numpy()
    e = np.clip(propensity_scores(df, treatment, covariates), clip, 1 - clip)
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    res = sm.WLS(y, sm.add_constant(t), weights=w).fit(cov_type="HC1")
    est, se = float(res.params[1]), float(res.bse[1])
    lo, hi = _interval(est, se)
    diag = overlap(df, treatment, covariates, clip)
    return Estimate(
        "ipw",
        est,
        se,
        lo,
        hi,
        len(y),
        {
            "covariates": list(covariates),
            "share_extreme_propensity": diag["share_extreme_propensity"],
            "ess_treated": diag["ess_treated"],
            "ess_control": diag["ess_control"],
            "max_abs_smd_before": diag["max_abs_smd_before"],
            "max_abs_smd_after": diag["max_abs_smd_after"],
        },
    )


def _panel_design(
    df: pd.DataFrame, unit: str, time: str, extra: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    for c in (unit, time):
        if c not in df.columns:
            raise KeyError(f"Unknown column: {c}")
    fe = pd.get_dummies(df[[unit, time]].astype(str), drop_first=True, dtype=float)
    X = sm.add_constant(
        pd.concat([extra.reset_index(drop=True), fe.reset_index(drop=True)], axis=1)
    )
    groups = pd.factorize(df[unit])[0]
    return X, groups


def _adoption(df: pd.DataFrame, unit: str, time: str, treatment: str) -> tuple[np.ndarray, Any]:
    d = _binary(df, treatment)
    group = df.assign(_d=d).groupby(unit)["_d"].transform("max").to_numpy()
    first = df.loc[d == 1].groupby(unit)[time].min()
    if first.nunique() > 1:
        raise ValueError("Staggered adoption is not supported; all units must start together")
    return group, _py(first.iloc[0])


def did(df: pd.DataFrame, unit: str, time: str, treatment: str, outcome: str) -> Estimate:
    """Two-way fixed-effects DiD (unit and period effects), SEs clustered by unit."""
    d = _binary(df, treatment)
    group, first = _adoption(df, unit, time, treatment)
    X, groups = _panel_design(df, unit, time, pd.DataFrame({treatment: d}))
    y = _numeric(df, [outcome])[outcome].to_numpy()
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    est, se = float(res.params[treatment]), float(res.bse[treatment])
    lo, hi = _interval(est, se)
    units = df.assign(_g=group).groupby(unit)["_g"].first()
    return Estimate(
        "did",
        est,
        se,
        lo,
        hi,
        len(y),
        {
            "n_units": int(len(units)),
            "n_treated_units": int(units.sum()),
            "n_periods": int(df[time].nunique()),
            "first_treated_period": first,
        },
    )


def event_study(df: pd.DataFrame, unit: str, time: str, treatment: str, outcome: str) -> EventStudy:
    """Treated-group x period coefficients relative to the last pre-treatment period.

    The pre-trend test is a joint cluster-robust Wald F-test that all pre-period coefficients
    are zero, with (q, n_clusters - 1) degrees of freedom.
    """
    group, first = _adoption(df, unit, time, treatment)
    periods = sorted(_py(p) for p in df[time].unique())
    pre = [p for p in periods if p < first]
    if len(pre) < 2:
        raise ValueError("Need at least two pre-treatment periods for an event study")
    ref = pre[-1]
    names = {p: f"g_x_{p}" for p in periods if p != ref}
    inter = pd.DataFrame({n: group * (df[time].to_numpy() == p) for p, n in names.items()})
    X, groups = _panel_design(df, unit, time, inter.astype(float))
    y = _numeric(df, [outcome])[outcome].to_numpy()
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    coefs = []
    for p, n in names.items():
        b, s = float(res.params[n]), float(res.bse[n])
        lo, hi = _interval(b, s)
        coefs.append(
            {"period": p, "pre": bool(p < first), "coef": b, "se": s, "ci_low": lo, "ci_high": hi}
        )
    pre_names = [names[p] for p in pre if p != ref]
    b = res.params[pre_names].to_numpy()
    V = res.cov_params().loc[pre_names, pre_names].to_numpy()
    q, g = len(pre_names), len(np.unique(groups))
    f = float(b @ np.linalg.solve(V, b) / q)
    p_value = float(stats.f.sf(f, q, g - 1))
    return EventStudy(ref, first, coefs, f, p_value, (q, g - 1))


def first_stage(
    df: pd.DataFrame, treatment: str, instrument: str, covariates: list[str]
) -> dict[str, Any]:
    """Treatment on instrument and covariates; F is the HC1-robust Wald F for the instrument."""
    X = sm.add_constant(_numeric(df, [instrument, *covariates]), has_constant="add")
    t = _numeric(df, [treatment])[treatment]
    res = sm.OLS(t, X).fit(cov_type="HC1")
    restricted = sm.OLS(t, X.drop(columns=[instrument])).fit()
    partial_r2 = 1 - res.ssr / restricted.ssr if restricted.ssr > 0 else 0.0
    coef, se = float(res.params[instrument]), float(res.bse[instrument])
    return {
        "instrument": instrument,
        "coef": coef,
        "se": se,
        "f_stat": float((coef / se) ** 2) if se > 0 else float("inf"),
        "partial_r2": float(partial_r2),
        "n": int(res.nobs),
    }


def two_sls(
    df: pd.DataFrame, treatment: str, outcome: str, instrument: str, covariates: list[str]
) -> Estimate:
    """Just-identified 2SLS with HC1 robust standard errors."""
    if instrument in (treatment, outcome) or instrument in covariates:
        raise ValueError("The instrument must differ from treatment, outcome, and covariates")
    W = _numeric(df, covariates).to_numpy() if covariates else np.empty((len(df), 0))
    ones = np.ones((len(df), 1))
    X = np.column_stack([ones, _numeric(df, [treatment]).to_numpy(), W])
    Z = np.column_stack([ones, _numeric(df, [instrument]).to_numpy(), W])
    y = _numeric(df, [outcome])[outcome].to_numpy()
    Xhat = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    beta = np.linalg.solve(Xhat.T @ Xhat, Xhat.T @ y)
    u = y - X @ beta
    n, k = X.shape
    bread = np.linalg.inv(Xhat.T @ Xhat)
    meat = (Xhat * u[:, None] ** 2).T @ Xhat
    V = bread @ meat @ bread * n / (n - k)
    est, se = float(beta[1]), float(np.sqrt(V[1, 1]))
    lo, hi = _interval(est, se)
    fs = first_stage(df, treatment, instrument, covariates)
    ols = regression_adjustment(df, treatment, outcome, covariates)
    return Estimate(
        "iv",
        est,
        se,
        lo,
        hi,
        n,
        {
            "instrument": instrument,
            "covariates": list(covariates),
            "first_stage_f": fs["f_stat"],
            "first_stage_coef": fs["coef"],
            "partial_r2": fs["partial_r2"],
            "ols_estimate": ols.estimate,
        },
    )
