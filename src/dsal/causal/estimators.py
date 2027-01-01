"""Deterministic estimators and diagnostics for the causal agent.

Every function returns numbers (estimate, standard error, interval, diagnostics), never a verdict:
deciding whether an assumption holds is the agent's job, and grading that decision is the
evaluator's. Intervals are normal-approximation 95% intervals.
"""

from __future__ import annotations

import math
import re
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
    coefficient_covariance: list[list[float]] = field(repr=False)

    def honest_did_inputs(self) -> dict[str, Any]:
        """Return the ordered event-study vector and covariance for HonestDiD in R."""
        pre = [row for row in self.coefficients if row["pre"]]
        post = [row for row in self.coefficients if not row["pre"]]
        if not pre or not post:
            raise ValueError("HonestDiD export needs pre-treatment and post-treatment coefficients")
        periods = (
            [row["period"] for row in pre]
            + [self.reference_period]
            + [row["period"] for row in post]
        )
        try:
            numeric_periods = np.asarray([float(period) for period in periods], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "HonestDiD export needs numeric, equally spaced period labels"
            ) from exc
        if not np.isfinite(numeric_periods).all():
            raise ValueError("HonestDiD export needs numeric, equally spaced period labels")
        gaps = np.diff(numeric_periods)
        if len(gaps) and (gaps[0] <= 0 or not np.allclose(gaps, gaps[0])):
            raise ValueError("HonestDiD export needs numeric, equally spaced period labels")
        if len(self.coefficient_covariance) != len(self.coefficients) or any(
            len(row) != len(self.coefficients) for row in self.coefficient_covariance
        ):
            raise ValueError("Event-study covariance does not match the coefficient vector")
        return {
            "schema_version": 1,
            "method": "Two-way fixed-effects event study, standard errors clustered by unit",
            "reference_period": _py(self.reference_period),
            "first_treated_period": _py(self.first_treated_period),
            "coefficient_periods": [_py(row["period"]) for row in self.coefficients],
            "betahat": [float(row["coef"]) for row in self.coefficients],
            "sigma": self.coefficient_covariance,
            "num_pre_periods": len(pre),
            "num_post_periods": len(post),
        }

    def to_dict(self, *, include_honest_did: bool = False) -> dict[str, Any]:
        result = _round(
            {
                "reference_period": self.reference_period,
                "first_treated_period": self.first_treated_period,
                "coefficients": self.coefficients,
                "pretrend_f": self.pretrend_f,
                "pretrend_p": self.pretrend_p,
                "pretrend_df": self.pretrend_df,
            }
        )
        if include_honest_did:
            try:
                # Keep the full-precision vector and covariance for downstream inference.
                result["honest_did_inputs"] = self.honest_did_inputs()
            except ValueError as exc:
                result["honest_did_inputs_unavailable"] = str(exc)
        return result


@dataclass
class PolicyValueResult:
    """Doubly robust value estimates for a fixed binary policy and two baselines."""

    policy: Estimate
    treat_all: Estimate
    treat_none: Estimate
    improvement_vs_treat_all: Estimate
    improvement_vs_treat_none: Estimate

    def to_dict(self) -> dict[str, Any]:
        return {
            name: estimate.to_dict()
            for name, estimate in (
                ("policy", self.policy),
                ("treat_all", self.treat_all),
                ("treat_none", self.treat_none),
                ("improvement_vs_treat_all", self.improvement_vs_treat_all),
                ("improvement_vs_treat_none", self.improvement_vs_treat_none),
            )
        }


@dataclass
class GroupPolicyValue:
    """Policy value estimates for one observed group in a fixed evaluation."""

    group_value: Any
    n: int
    result: PolicyValueResult

    def to_dict(self) -> dict[str, Any]:
        group_value = _py(self.group_value)
        if isinstance(group_value, pd.Timestamp):
            group_value = group_value.isoformat()
        elif not isinstance(group_value, (str, int, float, bool)) and group_value is not None:
            group_value = str(group_value)
        return {
            "group_value": group_value,
            "n": self.n,
            **self.result.to_dict(),
        }


@dataclass
class GroupedPolicyValueResult:
    """Overall and group-conditional values for one frozen treatment policy."""

    group_column: str
    overall: PolicyValueResult
    groups: list[GroupPolicyValue]
    familywise_alpha: float | None = None
    family_size: int | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "group_column": self.group_column,
            "overall": self.overall.to_dict(),
            "groups": [group.to_dict() for group in self.groups],
        }
        if self.familywise_alpha is None:
            result["inference_note"] = (
                "Group intervals are pointwise 95% intervals. They are not adjusted for "
                "multiple comparisons and do not establish fairness or causal identification."
            )
        else:
            result["interval_adjustment"] = "Bonferroni"
            result["familywise_alpha"] = self.familywise_alpha
            result["family_size"] = self.family_size
            result["inference_note"] = (
                "Bonferroni intervals cover all five reported estimates in every group as one "
                "family under the stated interval approximations. This does not establish "
                "fairness or causal identification."
            )
        return result


def _clustered_policy_folds(
    treatment: np.ndarray, cluster_ids: np.ndarray, n_clusters: int, folds: int, seed: int
) -> np.ndarray:
    cluster_arm_counts = np.zeros((n_clusters, 2), dtype=int)
    np.add.at(cluster_arm_counts, (cluster_ids, treatment.astype(int)), 1)
    if np.any(np.sum(cluster_arm_counts > 0, axis=0) < folds):
        raise ValueError("Each treatment group must occur in at least folds clusters")

    rng = np.random.default_rng(seed)
    tie_break = rng.random(n_clusters)
    order = np.lexsort((tie_break, -cluster_arm_counts.max(axis=1)))
    fold_arm_counts = np.zeros((folds, 2), dtype=int)
    cluster_fold = np.full(n_clusters, -1, dtype=int)
    arm_totals = np.maximum(cluster_arm_counts.sum(axis=0), 1)
    for cluster_index in order:
        candidates: list[tuple[float, float, int]] = []
        for candidate in rng.permutation(folds):
            proposed = fold_arm_counts.copy()
            proposed[candidate] += cluster_arm_counts[cluster_index]
            scaled = proposed / arm_totals
            balance = float(np.square(scaled - scaled.mean(axis=0)).sum())
            candidates.append((balance, rng.random(), int(candidate)))
        chosen = min(candidates)[2]
        cluster_fold[cluster_index] = chosen
        fold_arm_counts[chosen] += cluster_arm_counts[cluster_index]
    return cluster_fold[cluster_ids]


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
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError("All values must be finite numeric values")
    return out


def _validate_covariates(covariates: list[str], forbidden: set[str]) -> None:
    """Reject malformed covariate lists and variables that would leak model inputs."""
    if any(not isinstance(column, str) or not column.strip() for column in covariates):
        raise ValueError("Covariate names must be non-empty strings")
    if len(covariates) != len(set(covariates)):
        raise ValueError("Covariates must not contain duplicates")
    overlap = sorted(set(covariates) & forbidden)
    if overlap:
        raise ValueError(f"Covariates must not include model variables: {overlap}")


def _binary(df: pd.DataFrame, col: str) -> np.ndarray:
    t = _numeric(df, [col])[col].to_numpy()
    if t.size == 0:
        raise ValueError("At least one observation is required")
    if not np.isin(t, [0.0, 1.0]).all():
        raise ValueError(f"{col} must be a 0/1 treatment indicator")
    if t.min() == t.max():
        raise ValueError(f"{col} has no variation")
    return t


def naive_difference(df: pd.DataFrame, treatment: str, outcome: str) -> Estimate:
    t = _binary(df, treatment)
    y = _numeric(df, [outcome])[outcome].to_numpy()
    y1, y0 = y[t == 1], y[t == 0]
    if len(y1) < 2 or len(y0) < 2:
        raise ValueError(
            "At least two observations per treatment group are required for a standard error"
        )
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
    _validate_covariates(covariates, {treatment, outcome})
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


def ols_ovb_sensitivity(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    *,
    alpha: float = 0.05,
    r2_treatment: float | None = None,
    r2_outcome: float | None = None,
) -> dict[str, Any]:
    """Quantify OLS sensitivity to omitted confounding with partial-R² parameters.

    This implements the Cinelli-Hazlett omitted-variable-bias formulas for classical OLS
    standard errors. It is not calibrated for the HC1/clustered intervals returned by other
    estimators in this module.
    """
    _validate_covariates(covariates, {treatment, outcome})
    try:
        alpha = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be finite and strictly between 0 and 1") from exc
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between 0 and 1")
    supplied = (r2_treatment is not None, r2_outcome is not None)
    if supplied[0] != supplied[1]:
        raise ValueError("r2_treatment and r2_outcome must be supplied together")

    def partial_r2(value: float, name: str) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite and in [0, 1)") from exc
        if not np.isfinite(result) or not 0 <= result < 1:
            raise ValueError(f"{name} must be finite and in [0, 1)")
        return result

    if supplied[0]:
        r2_treatment = partial_r2(r2_treatment, "r2_treatment")
        r2_outcome = partial_r2(r2_outcome, "r2_outcome")

    required = [treatment, outcome, *covariates]
    data = _numeric(df, required)
    if len(data) == 0:
        raise ValueError("At least one observation is required")
    t = data[treatment]
    if not set(t.unique()) <= {0.0, 1.0} or t.nunique() != 2:
        raise ValueError(f"{treatment} must be a 0/1 treatment indicator with both groups")

    outcome_x = sm.add_constant(data[[treatment, *covariates]], has_constant="add")
    treatment_x = sm.add_constant(data[covariates], has_constant="add")
    if np.linalg.matrix_rank(outcome_x.to_numpy(dtype=float)) != outcome_x.shape[1]:
        raise ValueError("OLS outcome design is rank-deficient; remove collinear covariates")
    if np.linalg.matrix_rank(treatment_x.to_numpy(dtype=float)) != treatment_x.shape[1]:
        raise ValueError("OLS treatment design is rank-deficient; remove collinear covariates")
    fit = sm.OLS(data[outcome], outcome_x).fit()
    df_resid = int(fit.df_resid)
    if df_resid < 2:
        raise ValueError("At least two residual degrees of freedom are required")
    estimate = float(fit.params[treatment])
    se = float(fit.bse[treatment])
    if not np.isfinite(se) or se <= 0:
        raise ValueError("The treatment coefficient must have a positive finite standard error")
    t_stat = estimate / se
    partial_r2_treatment_outcome = float(t_stat**2 / (t_stat**2 + df_resid))

    def model_sse(target: pd.Series, predictors: list[str]) -> float:
        x = sm.add_constant(data[predictors], has_constant="add")
        return float(sm.OLS(target, x).fit().ssr)

    treatment_benchmarks: dict[str, float] = {}
    outcome_benchmarks: dict[str, float] = {}
    full_treatment_sse = model_sse(t, covariates)
    full_outcome_sse = float(fit.ssr)
    for covariate in covariates:
        remaining = [column for column in covariates if column != covariate]
        reduced_treatment_sse = model_sse(t, remaining)
        reduced_outcome_sse = model_sse(data[outcome], [treatment, *remaining])
        treatment_benchmarks[covariate] = max(
            0.0, min(1.0, (reduced_treatment_sse - full_treatment_sse) / reduced_treatment_sse)
        )
        outcome_benchmarks[covariate] = max(
            0.0, min(1.0, (reduced_outcome_sse - full_outcome_sse) / reduced_outcome_sse)
        )

    def robustness_value(q: float, significance_alpha: float) -> float:
        f_q = q * abs(t_stat) / np.sqrt(df_resid)
        if significance_alpha == 1.0:
            f_critical = 0.0
        else:
            # The sensitivity-adjusted model adds an omitted term, so its t critical value uses
            # one fewer residual degree of freedom (Cinelli-Hazlett, 2020, equation 5).
            f_critical = abs(stats.t.ppf(significance_alpha / 2, df_resid - 1)) / np.sqrt(
                df_resid - 1
            )
        f_adjusted = f_q - f_critical
        if f_adjusted <= 0:
            return 0.0
        if f_critical > 0 and f_q > 1 / f_critical:
            return float((f_q**2 - f_critical**2) / (1 + f_q**2))
        return float(0.5 * (np.sqrt(f_adjusted**4 + 4 * f_adjusted**2) - f_adjusted**2))

    result: dict[str, Any] = {
        "method": "Cinelli-Hazlett partial-R2 omitted-variable sensitivity for classical OLS",
        "n": len(data),
        "covariates": list(covariates),
        "estimate": estimate,
        "classical_se": se,
        "classical_ci_low": float(estimate - stats.t.ppf(1 - alpha / 2, df_resid) * se),
        "classical_ci_high": float(estimate + stats.t.ppf(1 - alpha / 2, df_resid) * se),
        "df_resid": df_resid,
        "t_statistic": float(t_stat),
        "partial_r2_treatment_outcome": partial_r2_treatment_outcome,
        "robustness_value_to_zero": robustness_value(1.0, 1.0),
        "robustness_value_to_lose_significance": robustness_value(1.0, alpha),
        "alpha": alpha,
        "benchmark_partial_r2_treatment": treatment_benchmarks,
        "benchmark_partial_r2_outcome": outcome_benchmarks,
        "interpretation_limits": [
            "These values describe omitted-variable strength under a linear OLS model; they do not establish that the estimate is causal.",
            "Benchmark partial R2 values measure conditional association, not whether a measured variable is a confounder.",
            "Classical OLS standard errors are used. Do not interpret these intervals as HC1 or clustered sensitivity results.",
        ],
    }
    if supplied[0]:
        bias = se * np.sqrt(df_resid * r2_treatment * r2_outcome / (1 - r2_treatment))
        adjusted_estimate = estimate - np.sign(estimate) * bias
        adjusted_se = se * np.sqrt(
            (1 - r2_outcome) / (1 - r2_treatment) * df_resid / (df_resid - 1)
        )
        critical = stats.t.ppf(1 - alpha / 2, df_resid - 1)
        result["hypothetical_confounded_result"] = {
            "r2_treatment": r2_treatment,
            "r2_outcome": r2_outcome,
            "worst_direction_bias": float(bias),
            "adjusted_estimate": float(adjusted_estimate),
            "adjusted_se": float(adjusted_se),
            "adjusted_ci_low": float(adjusted_estimate - critical * adjusted_se),
            "adjusted_ci_high": float(adjusted_estimate + critical * adjusted_se),
        }
    return result


def propensity_scores(df: pd.DataFrame, treatment: str, covariates: list[str]) -> np.ndarray:
    _validate_covariates(covariates, {treatment})
    t = _binary(df, treatment)
    if not covariates:
        return np.full(len(t), t.mean())
    X = sm.add_constant(_numeric(df, covariates), has_constant="add")
    res = sm.Logit(t, X).fit(disp=0, maxiter=200)
    return np.asarray(res.predict(X), dtype=float)


def _weighted_mean_var(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    scale = float(w.max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("weights must have positive finite mass in each treatment group")
    normalized = w / scale
    if np.any((w > 0) & (normalized == 0)):
        raise ValueError("weight range exceeds floating-point precision for balance diagnostics")
    m = float(np.average(x, weights=normalized))
    sum_w = float(normalized.sum())
    sum_w_squared = float(np.dot(normalized, normalized))
    denominator = sum_w - sum_w_squared / sum_w
    if denominator <= 0:
        return m, float("nan")
    variance = float(np.dot(normalized, (x - m) ** 2) / denominator)
    return m, variance


def _validate_clip(clip: float) -> float:
    """Require a probability threshold that leaves a non-empty clipping interval."""
    try:
        value = float(clip)
    except (TypeError, ValueError) as exc:
        raise ValueError("clip must be a finite number strictly between 0 and 0.5") from exc
    upper = 1.0 - value
    if not np.isfinite(value) or not 0 < value < 0.5 or not value < upper < 1.0:
        raise ValueError("clip must be a finite number strictly between 0 and 0.5")
    return value


def balance(
    df: pd.DataFrame, treatment: str, covariates: list[str], weights: np.ndarray | None = None
) -> dict[str, float | None]:
    """Weighted-mean difference scaled by pooled weighted sample SD; undefined values are None."""
    _validate_covariates(covariates, {treatment})
    t = _binary(df, treatment)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != t.shape or not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
        raise ValueError("weights must be finite, non-negative, and match the observations")
    if any(not np.any(w[t == group] > 0) for group in (0, 1)):
        raise ValueError("weights must have positive finite mass in each treatment group")
    if covariates and (np.count_nonzero(t == 1) < 2 or np.count_nonzero(t == 0) < 2):
        raise ValueError(
            "At least two observations per treatment group are required to estimate balance"
        )
    out = {}
    for c in covariates:
        x = _numeric(df, [c])[c].to_numpy()
        m1, v1 = _weighted_mean_var(x[t == 1], w[t == 1])
        m0, v0 = _weighted_mean_var(x[t == 0], w[t == 0])
        scale = np.sqrt((v1 + v0) / 2)
        difference = m1 - m0
        out[c] = float(difference / scale) if scale > 0 else (0.0 if difference == 0 else None)
    return out


def overlap(
    df: pd.DataFrame, treatment: str, covariates: list[str], clip: float = 0.01
) -> dict[str, Any]:
    """Propensity distribution by group, effective sample sizes, and balance before/after IPW."""
    clip = _validate_clip(clip)
    t = _binary(df, treatment)
    raw_e = propensity_scores(df, treatment, covariates)
    e = np.clip(raw_e, clip, 1 - clip)
    w = np.where(t == 1, 1 / e, 1 / (1 - e))

    def ess(v: np.ndarray) -> float:
        return float(v.sum() ** 2 / (v**2).sum())

    def quantiles(v: np.ndarray) -> dict[str, float]:
        return {f"q{int(q * 100):02d}": float(np.quantile(v, q)) for q in (0, 0.05, 0.5, 0.95, 1)}

    before = balance(df, treatment, covariates)
    after = balance(df, treatment, covariates, w)

    def max_abs_smd(values: dict[str, float | None]) -> float | None:
        if any(value is None for value in values.values()):
            return None
        return max((abs(value) for value in values.values() if value is not None), default=0.0)

    return {
        "propensity_treated": quantiles(e[t == 1]),
        "propensity_control": quantiles(e[t == 0]),
        "share_extreme_propensity": float(((raw_e < 0.05) | (raw_e > 0.95)).mean()),
        "ess_treated": ess(w[t == 1]),
        "ess_control": ess(w[t == 0]),
        "max_weight": float(w.max()),
        "weight_cv": float(w.std(ddof=0) / w.mean()),
        "smd_before": before,
        "smd_after": after,
        "max_abs_smd_before": max_abs_smd(before),
        "max_abs_smd_after": max_abs_smd(after),
    }


def ipw(
    df: pd.DataFrame, treatment: str, outcome: str, covariates: list[str], clip: float = 0.01
) -> Estimate:
    """Normalized (Hajek) inverse-propensity-weighted ATE from a logistic propensity model.

    The SE comes from weighted least squares with HC1 and ignores propensity estimation error,
    which is usually conservative for the ATE.
    """
    clip = _validate_clip(clip)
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
            "max_weight": diag["max_weight"],
            "weight_cv": diag["weight_cv"],
            "max_abs_smd_before": diag["max_abs_smd_before"],
            "max_abs_smd_after": diag["max_abs_smd_after"],
        },
    )


def cross_fitted_aipw(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    folds: int = 5,
    seed: int = 0,
    clip: float = 0.01,
    cluster: str | None = None,
) -> Estimate:
    """Cross-fitted AIPW ATE with logistic propensity and arm-specific linear outcome models.

    The influence-function standard error is appropriate for iid rows under unconfoundedness,
    overlap, and correct specification of either the propensity or both outcome regressions. Pass
    ``cluster`` for repeated observations within independent groups. Clustered folds keep each
    group in one held-out fold, and inference uses a CR1 standard error with a t reference
    distribution. Cross-fitting prevents each row from training the nuisance predictions used in
    its own score. This parametric implementation does not make misspecified models correct.
    Propensity clipping can introduce bias when it truncates true propensities, so the clipped
    share is reported.
    """
    clip = _validate_clip(clip)
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or folds < 2:
        raise ValueError("folds must be an integer of at least 2")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if cluster is not None:
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError("cluster must name a column with cluster identifiers")
        if cluster in (treatment, outcome):
            raise ValueError("cluster must be separate from treatment and outcome")
        _validate_covariates(covariates, {treatment, outcome, cluster})
        if cluster not in df.columns:
            raise KeyError(f"Unknown cluster column: {cluster}")

    t = _binary(df, treatment)
    y = _numeric(df, [outcome])[outcome].to_numpy()
    x = _numeric(df, covariates).to_numpy() if covariates else np.empty((len(t), 0))
    cluster_ids: np.ndarray | None = None
    if cluster is None:
        arm_counts = np.bincount(t.astype(int), minlength=2)
        if (arm_counts < folds).any():
            raise ValueError("Each treatment group needs at least one observation per fold")

        rng = np.random.default_rng(seed)
        fold_id = np.empty(len(t), dtype=int)
        for arm in (0, 1):
            indices = rng.permutation(np.flatnonzero(t == arm))
            fold_id[indices] = np.arange(len(indices)) % folds
    else:
        if df[cluster].isna().any():
            raise ValueError("Cluster identifiers must not be missing")
        cluster_ids, unique_clusters = pd.factorize(df[cluster], sort=False)
        if len(unique_clusters) < max(2, folds):
            raise ValueError("Clustered AIPW needs at least folds clusters")
        fold_id = _clustered_policy_folds(t, cluster_ids, len(unique_clusters), folds, seed)

    design = np.column_stack((np.ones(len(t)), x))
    raw_e = np.empty(len(t), dtype=float)
    mu0 = np.empty(len(t), dtype=float)
    mu1 = np.empty(len(t), dtype=float)
    for fold in range(folds):
        train = fold_id != fold
        test = ~train
        train_counts = np.bincount(t[train].astype(int), minlength=2)
        if (train_counts < x.shape[1] + 2).any():
            raise ValueError(
                "Each fold needs at least covariates + 2 training observations "
                "in each treatment group"
            )
        if x.shape[1]:
            propensity = sm.Logit(t[train], design[train]).fit(disp=0, maxiter=200)
            if not propensity.mle_retvals.get("converged", False):
                raise RuntimeError("Cross-fitted logistic propensity model did not converge")
            raw_e[test] = propensity.predict(design[test])
        else:
            raw_e[test] = t[train].mean()
        for arm, predictions in ((0, mu0), (1, mu1)):
            arm_train = train & (t == arm)
            coefficients, _, rank, _ = np.linalg.lstsq(design[arm_train], y[arm_train], rcond=None)
            if rank < design.shape[1]:
                raise ValueError("Cross-fitted outcome model design is rank deficient")
            predictions[test] = design[test] @ coefficients

    if not np.isfinite(raw_e).all() or (raw_e < 0).any() or (raw_e > 1).any():
        raise ValueError("Cross-fitted propensity predictions must be finite probabilities")
    if not np.isfinite(mu0).all() or not np.isfinite(mu1).all():
        raise ValueError("Cross-fitted outcome predictions must be finite")

    e = np.clip(raw_e, clip, 1 - clip)
    scores = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    if not np.isfinite(scores).all():
        raise ValueError("Cross-fitted AIPW scores must be finite")
    estimate = float(scores.mean())
    if cluster_ids is None:
        se = float(scores.std(ddof=1) / np.sqrt(len(scores)))
        lo, hi = _interval(estimate, se)
    else:
        n_clusters = int(cluster_ids.max()) + 1
        centered_sums = np.bincount(cluster_ids, weights=scores - estimate, minlength=n_clusters)
        se = float(
            np.sqrt(n_clusters / (n_clusters - 1) * np.square(centered_sums).sum()) / len(scores)
        )
        critical = float(stats.t.ppf(0.975, df=n_clusters - 1))
        lo, hi = estimate - critical * se, estimate + critical * se
    weights = np.where(t == 1, 1 / e, 1 / (1 - e))
    before = balance(df, treatment, covariates)
    after = balance(df, treatment, covariates, weights)

    def effective_sample_size(values: np.ndarray) -> float:
        return float(values.sum() ** 2 / np.square(values).sum())

    def max_abs_smd(values: dict[str, float | None]) -> float | None:
        if any(value is None for value in values.values()):
            return None
        return max((abs(value) for value in values.values() if value is not None), default=0.0)

    return Estimate(
        "aipw",
        estimate,
        se,
        lo,
        hi,
        len(y),
        {
            "covariates": list(covariates),
            "folds": folds,
            "seed": int(seed),
            "propensity_model": "logistic regression",
            "outcome_model": "separate linear regression by treatment arm",
            "share_extreme_propensity": float(((raw_e < 0.05) | (raw_e > 0.95)).mean()),
            "share_clipped_propensity": float(((raw_e < clip) | (raw_e > 1 - clip)).mean()),
            "ess_treated": effective_sample_size(weights[t == 1]),
            "ess_control": effective_sample_size(weights[t == 0]),
            "max_weight": float(weights.max()),
            "max_abs_smd_before": max_abs_smd(before),
            "max_abs_smd_after": max_abs_smd(after),
            "cluster_column": cluster,
            "n_clusters": int(cluster_ids.max()) + 1 if cluster_ids is not None else None,
            "clusters_with_treated_rows": (
                int(np.unique(cluster_ids[t == 1]).size) if cluster_ids is not None else None
            ),
            "clusters_with_control_rows": (
                int(np.unique(cluster_ids[t == 0]).size) if cluster_ids is not None else None
            ),
            "standard_error_type": "cluster-robust CR1" if cluster_ids is not None else "iid",
        },
    )


def cross_fitted_policy_value(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    policy: str,
    folds: int = 5,
    seed: int = 0,
    clip: float = 0.01,
    cluster: str | None = None,
) -> PolicyValueResult:
    """Estimate value for a fixed binary treatment rule with cross-fitted DR scores.

    The policy column must contain only pre-treatment decisions from a frozen or independently
    trained rule. Under iid sampling, unconfoundedness, overlap, and correct specification of
    either the propensity model or both outcome models, the scores estimate mean outcomes under
    the policy, treat-all, and treat-none rules. Without ``cluster``, folds and standard errors
    use independent rows. With ``cluster``, all rows in each cluster stay in one held-out fold,
    and intervals use cluster-robust standard errors with a t reference distribution. Clustered
    inference requires at least two independent clusters. This parametric implementation does
    not fix misspecified nuisance models or positivity failures.
    """
    clip = _validate_clip(clip)
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or folds < 2:
        raise ValueError("folds must be an integer of at least 2")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(policy, str) or not policy.strip():
        raise ValueError("policy must name a column with binary treatment decisions")
    forbidden = {treatment, outcome, policy}
    if cluster is not None:
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError("cluster must name a column with cluster identifiers")
        forbidden.add(cluster)
    _validate_covariates(covariates, forbidden)
    if policy not in df.columns:
        raise KeyError(f"Unknown policy column: {policy}")
    if cluster is not None and cluster not in df.columns:
        raise KeyError(f"Unknown cluster column: {cluster}")

    t = _binary(df, treatment)
    y = _numeric(df, [outcome])[outcome].to_numpy()
    policy_values = _numeric(df, [policy])[policy].to_numpy()
    if not np.isin(policy_values, [0.0, 1.0]).all():
        raise ValueError("Policy decisions must be binary 0/1 values")
    decisions = policy_values.astype(int)
    x = _numeric(df, covariates).to_numpy() if covariates else np.empty((len(t), 0))
    cluster_ids: np.ndarray | None = None
    if cluster is None:
        arm_counts = np.bincount(t.astype(int), minlength=2)
        if (arm_counts < folds).any():
            raise ValueError("Each treatment group needs at least one observation per fold")
        rng = np.random.default_rng(seed)
        fold_id = np.empty(len(t), dtype=int)
        for arm in (0, 1):
            indices = rng.permutation(np.flatnonzero(t == arm))
            fold_id[indices] = np.arange(len(indices)) % folds
    else:
        if df[cluster].isna().any():
            raise ValueError("Cluster identifiers must not be missing")
        cluster_ids, unique_clusters = pd.factorize(df[cluster], sort=False)
        if len(unique_clusters) < max(2, folds):
            raise ValueError("Clustered policy evaluation needs at least folds clusters")
        fold_id = _clustered_policy_folds(t, cluster_ids, len(unique_clusters), folds, seed)

    design = np.column_stack((np.ones(len(t)), x))
    raw_e = np.empty(len(t), dtype=float)
    mu0 = np.empty(len(t), dtype=float)
    mu1 = np.empty(len(t), dtype=float)
    for fold in range(folds):
        train = fold_id != fold
        test = ~train
        train_counts = np.bincount(t[train].astype(int), minlength=2)
        if (train_counts < x.shape[1] + 2).any():
            raise ValueError(
                "Each fold needs at least covariates + 2 training observations "
                "in each treatment group"
            )
        if x.shape[1]:
            propensity = sm.Logit(t[train], design[train]).fit(disp=0, maxiter=200)
            if not propensity.mle_retvals.get("converged", False):
                raise RuntimeError("Cross-fitted logistic propensity model did not converge")
            raw_e[test] = propensity.predict(design[test])
        else:
            raw_e[test] = t[train].mean()
        for arm, predictions in ((0, mu0), (1, mu1)):
            arm_train = train & (t == arm)
            coefficients, _, rank, _ = np.linalg.lstsq(design[arm_train], y[arm_train], rcond=None)
            if rank < design.shape[1]:
                raise ValueError("Cross-fitted outcome model design is rank deficient")
            predictions[test] = design[test] @ coefficients

    if not np.isfinite(raw_e).all() or (raw_e < 0).any() or (raw_e > 1).any():
        raise ValueError("Cross-fitted propensity predictions must be finite probabilities")
    if not np.isfinite(mu0).all() or not np.isfinite(mu1).all():
        raise ValueError("Cross-fitted outcome predictions must be finite")

    e = np.clip(raw_e, clip, 1 - clip)

    def scores_for(rule: np.ndarray) -> np.ndarray:
        predicted = np.where(rule == 1, mu1, mu0)
        probability = np.where(rule == 1, e, 1 - e)
        score = predicted + (t == rule) * (y - predicted) / probability
        if not np.isfinite(score).all():
            raise ValueError("Cross-fitted policy value scores must be finite")
        return score

    policy_scores = scores_for(decisions)
    treat_all_scores = scores_for(np.ones(len(t), dtype=int))
    treat_none_scores = scores_for(np.zeros(len(t), dtype=int))
    policy_probability = np.where(decisions == 1, e, 1 - e)
    matched_weights = 1 / policy_probability[t == decisions]

    def score_estimate(name: str, values: np.ndarray, diagnostics: dict[str, Any]) -> Estimate:
        estimate = float(values.mean())
        if cluster_ids is None:
            se = float(values.std(ddof=1) / np.sqrt(len(values)))
            lo, hi = _interval(estimate, se)
        else:
            n_clusters = int(cluster_ids.max()) + 1
            centered_sums = np.bincount(
                cluster_ids, weights=values - estimate, minlength=n_clusters
            )
            se = float(
                np.sqrt(n_clusters / (n_clusters - 1) * np.square(centered_sums).sum())
                / len(values)
            )
            critical = float(stats.t.ppf(0.975, df=n_clusters - 1))
            lo, hi = estimate - critical * se, estimate + critical * se
        return Estimate(name, estimate, se, lo, hi, len(values), diagnostics)

    diagnostics = {
        "policy_column": policy,
        "covariates": list(covariates),
        "folds": int(folds),
        "seed": int(seed),
        "propensity_model": "logistic regression",
        "outcome_model": "separate linear regression by treatment arm",
        "cluster_column": cluster,
        "n_clusters": int(cluster_ids.max()) + 1 if cluster_ids is not None else None,
        "standard_error_type": "cluster-robust CR1" if cluster_ids is not None else "iid",
        "policy_treated_share": float(decisions.mean()),
        "observed_treated_share": float(t.mean()),
        "matched_rows": int(np.sum(t == decisions)),
        "share_extreme_propensity": float(((raw_e < 0.05) | (raw_e > 0.95)).mean()),
        "share_clipped_propensity": float(((raw_e < clip) | (raw_e > 1 - clip)).mean()),
        "minimum_policy_probability": float(policy_probability.min()),
        "max_policy_weight": float(matched_weights.max()) if matched_weights.size else None,
        "policy_weight_ess": (
            float(matched_weights.sum() ** 2 / np.square(matched_weights).sum())
            if matched_weights.size
            else None
        ),
    }

    def paired_lift(name: str, baseline_scores: np.ndarray) -> Estimate:
        return score_estimate(name, policy_scores - baseline_scores, diagnostics)

    return PolicyValueResult(
        policy=score_estimate("dr_policy_value", policy_scores, diagnostics),
        treat_all=score_estimate("dr_treat_all_value", treat_all_scores, diagnostics),
        treat_none=score_estimate("dr_treat_none_value", treat_none_scores, diagnostics),
        improvement_vs_treat_all=paired_lift("dr_policy_minus_treat_all", treat_all_scores),
        improvement_vs_treat_none=paired_lift("dr_policy_minus_treat_none", treat_none_scores),
    )


def cross_fitted_policy_value_by_group(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    policy: str,
    group_column: str,
    folds: int = 5,
    seed: int = 0,
    clip: float = 0.01,
    cluster: str | None = None,
    familywise_alpha: float | None = None,
) -> GroupedPolicyValueResult:
    """Evaluate one frozen binary policy overall and within each observed group.

    The overall result uses the full evaluation sample. Each group result fits its own
    cross-fitted nuisance models within that group. This estimates group-conditional policy
    values; it does not estimate treatment-effect heterogeneity or establish fairness. All
    observed groups must support the requested folds. By default, group intervals are pointwise.
    Set ``familywise_alpha`` to a value in (0, 1) to apply a Bonferroni adjustment across all
    five reported estimates for every group. Overall intervals remain pointwise.
    """
    if not isinstance(group_column, str) or not group_column.strip():
        raise ValueError("group_column must name a non-empty grouping column")
    if familywise_alpha is not None:
        if isinstance(familywise_alpha, bool) or not isinstance(
            familywise_alpha, (int, float, np.number)
        ):
            raise ValueError("familywise_alpha must be a finite number in (0, 1)")
        try:
            familywise_alpha = float(familywise_alpha)
        except OverflowError:
            raise ValueError("familywise_alpha must be a finite number in (0, 1)") from None
        if not math.isfinite(familywise_alpha) or not 0 < familywise_alpha < 1:
            raise ValueError("familywise_alpha must be a finite number in (0, 1)")
    if group_column not in df.columns:
        raise KeyError(f"Unknown group column: {group_column}")
    if list(df.columns).count(group_column) != 1:
        raise ValueError(f"group column {group_column!r} must exist exactly once")
    if cluster == group_column:
        raise ValueError(
            "group_column and cluster must differ; each group needs independent clusters"
        )
    if df[group_column].isna().any():
        raise ValueError("Group values must not be missing")
    if group_column in {treatment, outcome, policy} or group_column in covariates:
        raise ValueError(
            "group_column must be separate from treatment, outcome, policy, cluster, and covariates"
        )
    try:
        group_codes, group_values = pd.factorize(df[group_column], sort=False)
    except (TypeError, ValueError):
        raise ValueError("Group values must be scalar and hashable") from None
    if len(group_values) < 2:
        raise ValueError("At least two observed groups are required")

    overall = cross_fitted_policy_value(
        df,
        treatment,
        outcome,
        covariates,
        policy,
        folds=folds,
        seed=seed,
        clip=clip,
        cluster=cluster,
    )
    groups: list[GroupPolicyValue] = []
    family_size = len(group_values) * len(PolicyValueResult.__dataclass_fields__)
    adjusted_alpha = familywise_alpha / family_size if familywise_alpha is not None else None
    if adjusted_alpha is not None and (
        adjusted_alpha <= 0 or not math.isfinite(float(stats.norm.ppf(1 - adjusted_alpha / 2)))
    ):
        raise ValueError("familywise_alpha is too small for a finite interval adjustment")
    for code, value in enumerate(group_values):
        positions = np.flatnonzero(group_codes == code)
        try:
            result = cross_fitted_policy_value(
                df.iloc[positions],
                treatment,
                outcome,
                covariates,
                policy,
                folds=folds,
                seed=seed,
                clip=clip,
                cluster=cluster,
            )
        except (KeyError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Group {value!r} cannot be evaluated: {exc}") from exc
        if adjusted_alpha is not None:
            estimates = (
                result.policy,
                result.treat_all,
                result.treat_none,
                result.improvement_vs_treat_all,
                result.improvement_vs_treat_none,
            )
            n_clusters = result.policy.diagnostics["n_clusters"]
            critical = (
                stats.t.ppf(1 - adjusted_alpha / 2, df=n_clusters - 1)
                if n_clusters is not None
                else stats.norm.ppf(1 - adjusted_alpha / 2)
            )
            if not math.isfinite(float(critical)):
                raise ValueError("familywise_alpha is too small for a finite interval adjustment")
            for estimate in estimates:
                estimate.ci_low = estimate.estimate - critical * estimate.se
                estimate.ci_high = estimate.estimate + critical * estimate.se
        groups.append(GroupPolicyValue(value, len(positions), result))

    return GroupedPolicyValueResult(
        group_column,
        overall,
        groups,
        familywise_alpha=familywise_alpha,
        family_size=family_size if familywise_alpha is not None else None,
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


def _ordered_periods(values: pd.Series) -> list[Any]:
    """Sort periods chronologically for numeric and naturally sortable string labels."""
    if values.isna().any():
        raise ValueError("time periods must not contain missing values")
    periods = list(pd.unique(values))
    if not periods:
        raise ValueError("at least one time period is required")
    if all(isinstance(period, str) for period in periods):
        try:
            numeric = [float(period) for period in periods]
        except ValueError:
            numeric = []
        if numeric and np.isfinite(numeric).all():
            if len(set(numeric)) != len(numeric):
                raise ValueError("string time periods have ambiguous numeric ordering")
            return [period for _, period in sorted(zip(numeric, periods, strict=True))]
        return sorted(periods, key=_natural_period_key)
    try:
        return sorted(periods)
    except TypeError as exc:
        raise ValueError("time periods must use one consistently sortable type") from exc


def _natural_period_key(value: str) -> tuple[tuple[int, int | str], ...]:
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", value)
    )


def _first_treated_periods(
    df: pd.DataFrame, unit: str, time: str, treatment: np.ndarray
) -> tuple[np.ndarray, list[Any], list[Any]]:
    if df[unit].isna().any():
        raise ValueError("unit identifiers must not contain missing values")
    periods = _ordered_periods(df[time])
    rank = {period: index for index, period in enumerate(periods)}
    group = df.assign(_d=treatment).groupby(unit)["_d"].transform("max").to_numpy()
    ordered = df[[unit, time]].copy()
    ordered["_d"] = treatment
    ordered["_period_rank"] = ordered[time].map(rank)
    ordered = ordered.sort_values([unit, "_period_rank"], kind="stable")
    reversals = ordered.groupby(unit)["_d"].diff().lt(0)
    if reversals.any():
        raise ValueError("treatment must be absorbing after adoption")
    treated_rows = df.loc[treatment == 1, [unit, time]].copy()
    treated_rows["_period_rank"] = treated_rows[time].map(rank)
    first_rank_by_unit = treated_rows.groupby(unit)["_period_rank"].min()
    first_periods = [periods[int(period_rank)] for period_rank in first_rank_by_unit]
    return group, periods, first_periods


def _adoption(df: pd.DataFrame, unit: str, time: str, treatment: str) -> tuple[np.ndarray, Any]:
    d = _binary(df, treatment)
    group, _, first_periods = _first_treated_periods(df, unit, time, d)
    unique_first_periods = list(dict.fromkeys(first_periods))
    if len(unique_first_periods) > 1:
        raise ValueError("Staggered adoption is not supported; all units must start together")
    return group, _py(unique_first_periods[0])


def _cohorts(df: pd.DataFrame, unit: str, time: str, treatment: str) -> tuple[np.ndarray, list]:
    """Ever-treated indicator per row and the sorted distinct first-treated periods."""
    d = _binary(df, treatment)
    group, periods, first_periods = _first_treated_periods(df, unit, time, d)
    rank = {period: index for index, period in enumerate(periods)}
    return group, sorted((_py(p) for p in set(first_periods)), key=rank.__getitem__)


def did(
    df: pd.DataFrame,
    unit: str,
    time: str,
    treatment: str,
    outcome: str,
    allow_staggered: bool = False,
) -> Estimate:
    """Two-way fixed-effects DiD (unit and period effects), SEs clustered by unit.

    With `allow_staggered`, units may start treatment at different periods; the estimate is then
    the usual TWFE coefficient, which is biased when effects differ across cohorts or over time.
    The current interval uses the CR1 standard error with a normal critical value. It can
    under-cover when few clusters receive treatment; see the few-treated-cluster simulation.
    """
    d = _binary(df, treatment)
    first_diag: dict[str, Any]
    if allow_staggered:
        group, firsts = _cohorts(df, unit, time, treatment)
        first_diag = (
            {"first_treated_period": firsts[0]}
            if len(firsts) == 1
            else {"first_treated_periods": firsts}
        )
    else:
        group, first = _adoption(df, unit, time, treatment)
        first_diag = {"first_treated_period": first}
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
            **first_diag,
        },
    )


def event_study(df: pd.DataFrame, unit: str, time: str, treatment: str, outcome: str) -> EventStudy:
    """Treated-group x period coefficients relative to the last pre-treatment period.

    The pre-trend test is a joint cluster-robust Wald F-test that all pre-period coefficients
    are zero, with (q, n_clusters - 1) degrees of freedom.
    """
    group, first = _adoption(df, unit, time, treatment)
    periods = [_py(p) for p in _ordered_periods(df[time])]
    rank = {period: index for index, period in enumerate(periods)}
    first_rank = rank[first]
    pre = [p for p in periods if rank[p] < first_rank]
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
            {
                "period": p,
                "pre": rank[p] < first_rank,
                "coef": b,
                "se": s,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    pre_names = [names[p] for p in pre if p != ref]
    b = res.params[pre_names].to_numpy()
    V = res.cov_params().loc[pre_names, pre_names].to_numpy()
    q, g = len(pre_names), len(np.unique(groups))
    f = float(b @ np.linalg.solve(V, b) / q)
    p_value = float(stats.f.sf(f, q, g - 1))
    coefficient_names = list(names.values())
    covariance = res.cov_params().loc[coefficient_names, coefficient_names].to_numpy(dtype=float)
    return EventStudy(
        ref,
        first,
        coefs,
        f,
        p_value,
        (q, g - 1),
        covariance.tolist(),
    )


def first_stage(
    df: pd.DataFrame, treatment: str, instrument: str, covariates: list[str]
) -> dict[str, Any]:
    """Treatment on instrument and covariates; F is the HC1-robust Wald F for the instrument."""
    _validate_covariates(covariates, {treatment, instrument})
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
    _validate_covariates(covariates, {treatment, outcome, instrument})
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


def instrument_balance(
    df: pd.DataFrame, instrument: str, covariates: list[str], check_covariates: list[str]
) -> dict[str, Any]:
    """Does the instrument look as-good-as-random with respect to `check_covariates`?

    OLS of the instrument on the conditioning covariates plus the check covariates (HC1); the
    F statistic is the robust Wald test that every check-covariate coefficient is zero.
    """
    if not check_covariates:
        return {"check_covariates": [], "f_stat": None, "p_value": None, "coefs": {}}
    X = sm.add_constant(_numeric(df, [*covariates, *check_covariates]), has_constant="add")
    z = _numeric(df, [instrument])[instrument]
    res = sm.OLS(z, X).fit(cov_type="HC1")
    b = res.params[check_covariates].to_numpy()
    V = res.cov_params().loc[check_covariates, check_covariates].to_numpy()
    q = len(check_covariates)
    f = float(b @ np.linalg.solve(V, b) / q)
    return {
        "check_covariates": list(check_covariates),
        "f_stat": f,
        "p_value": float(stats.f.sf(f, q, res.df_resid)),
        "coefs": {c: float(res.params[c]) for c in check_covariates},
    }


def _tsls_beta(y: np.ndarray, X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    Xhat = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    return np.linalg.solve(Xhat.T @ Xhat, Xhat.T @ y)


def _validate_instruments(instruments: list[str], forbidden: set[str]) -> None:
    if not isinstance(instruments, list) or any(
        not isinstance(column, str) or not column.strip() for column in instruments
    ):
        raise ValueError("Instrument names must be a list of non-empty strings")
    if len(instruments) != len(set(instruments)):
        raise ValueError("Instrument names must not contain duplicates")
    overlap = sorted(set(instruments) & forbidden)
    if overlap:
        raise ValueError(
            f"Instruments must differ from treatment, outcome, and covariates: {overlap}"
        )


def overid_test(
    df: pd.DataFrame, treatment: str, outcome: str, instruments: list[str], covariates: list[str]
) -> dict[str, Any]:
    """Sargan over-identification test from 2SLS using every instrument at once.

    The statistic is n * R^2 from regressing the 2SLS residuals on all instruments and
    covariates, chi-squared with (number of instruments - 1) degrees of freedom. A small p-value
    says the instruments disagree, i.e. at least one violates exclusion; it cannot say which.
    """
    _validate_instruments(instruments, {treatment, outcome, *covariates})
    if len(instruments) < 2:
        raise ValueError("The over-identification test needs at least two instruments")
    W = _numeric(df, covariates).to_numpy() if covariates else np.empty((len(df), 0))
    ones = np.ones((len(df), 1))
    X = np.column_stack([ones, _numeric(df, [treatment]).to_numpy(), W])
    Z = np.column_stack([ones, _numeric(df, instruments).to_numpy(), W])
    y = _numeric(df, [outcome])[outcome].to_numpy()
    beta = _tsls_beta(y, X, Z)
    u = y - X @ beta
    fitted = Z @ np.linalg.lstsq(Z, u, rcond=None)[0]
    r2 = 1 - float(((u - fitted) ** 2).sum()) / float(((u - u.mean()) ** 2).sum())
    stat = len(y) * r2
    dof = len(instruments) - 1
    return {
        "instruments": list(instruments),
        "sargan_stat": float(stat),
        "df": dof,
        "p_value": float(stats.chi2.sf(stat, dof)),
        "estimate_all_instruments": float(beta[1]),
    }


def instrument_diagnostics(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    instruments: list[str],
    covariates: list[str],
    check_covariates: list[str],
) -> dict[str, Any]:
    """Per candidate instrument: first stage, balance on observed covariates, and its own 2SLS
    estimate; with two or more candidates, the Sargan over-identification test."""
    if not instruments:
        raise ValueError("Give at least one candidate instrument")
    per = []
    for z in instruments:
        iv = two_sls(df, treatment, outcome, z, covariates)
        fs = first_stage(df, treatment, z, covariates)
        per.append(
            {
                "instrument": z,
                "first_stage_f": fs["f_stat"],
                "first_stage_coef": fs["coef"],
                "balance": instrument_balance(
                    df, z, covariates, [c for c in check_covariates if c != z]
                ),
                "iv_estimate": iv.estimate,
                "iv_ci_low": iv.ci_low,
                "iv_ci_high": iv.ci_high,
            }
        )
    out: dict[str, Any] = {"covariates": list(covariates), "instruments": per}
    if len(instruments) >= 2:
        out["overidentification"] = overid_test(df, treatment, outcome, instruments, covariates)
    return _round(out)


def staggered_did(
    df: pd.DataFrame,
    unit: str,
    time: str,
    treatment: str,
    outcome: str,
    comparison_group: str = "never_treated",
) -> Estimate:
    """Estimate group-time effects with never-treated or not-yet-treated controls.

    Each cohort-period contrast uses the cohort's last pre-treatment period as its baseline.
    The overall estimate averages supported post-treatment cells by cohort size. With
    ``comparison_group="not_yet_treated"``, periods without at least two untreated controls
    are omitted. The reported estimand then covers supported treated unit-periods only.
    Each treatment cohort and the never-treated control cohort must contain at least two units
    so the cohort-level influence variance can be estimated.
    Standard errors use unit-level influence contributions and account for repeated use of
    units across cells. Units are independent and cohort sizes are treated as fixed.
    """
    if not isinstance(comparison_group, str) or comparison_group not in {
        "never_treated",
        "not_yet_treated",
    }:
        raise ValueError("comparison_group must be 'never_treated' or 'not_yet_treated'")
    for c in (unit, time):
        if c not in df.columns:
            raise KeyError(f"Unknown column: {c}")
    ordered_periods = _ordered_periods(df[time])
    d = _binary(df, treatment)
    y = _numeric(df, [outcome])[outcome].to_numpy()
    long = pd.DataFrame({"u": df[unit].to_numpy(), "p": df[time].to_numpy(), "y": y, "d": d})
    if long.duplicated(["u", "p"]).any():
        raise ValueError("Each unit must appear once per period")
    wide_y = long.pivot(index="u", columns="p", values="y").reindex(columns=ordered_periods)
    if wide_y.isna().any().any():
        raise ValueError("staggered_did needs a balanced panel: every unit in every period")
    D = long.pivot(index="u", columns="p", values="d").reindex(columns=ordered_periods).to_numpy()
    Y = wide_y.to_numpy()
    periods = [_py(p) for p in ordered_periods]
    if (np.diff(D, axis=1) < 0).any():
        raise ValueError("Treatment must stay on once it starts")
    ever = D.max(axis=1) == 1
    first_idx = np.where(ever, D.argmax(axis=1), -1)
    never = ~ever
    n_never = int(never.sum())
    cohorts = sorted({int(g) for g in first_idx[ever]})
    if comparison_group == "never_treated" and n_never < 2:
        raise ValueError("Need at least two never-treated units as the comparison group")
    if comparison_group == "not_yet_treated" and n_never == 1:
        raise ValueError(
            "Not-yet-treated inference needs at least two units in every comparison cohort"
        )
    if cohorts[0] == 0:
        raise ValueError("Units treated in the first period have no pre-treatment period")
    sizes = {g: int((first_idx == g).sum()) for g in cohorts}
    if min(sizes.values()) < 2:
        raise ValueError("Every cohort needs at least two units")
    n_t = Y.shape[1]

    cells: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float, float]] = {}
    unsupported: list[dict[str, Any]] = []
    group_time: list[dict[str, Any]] = []
    for g in cohorts:
        treated = first_idx == g
        for t in range(n_t):
            if t == g - 1:
                continue
            if comparison_group == "never_treated":
                control = never
            elif t >= g:
                control = never | (first_idx > t)
            else:
                # Keep controls untreated through g - 1 and exclude the cohort under test.
                control = never | (first_idx > g)
            n_control = int(control.sum())
            if n_control < 2:
                unsupported.append(
                    {
                        "cohort": periods[g],
                        "period": periods[t],
                        "post": bool(t >= g),
                        "n_controls": n_control,
                    }
                )
                continue
            treated_change = Y[treated, t] - Y[treated, g - 1]
            control_change = Y[control, t] - Y[control, g - 1]
            cells[(g, t)] = (
                treated,
                control,
                float(treated_change.mean()),
                float(control_change.mean()),
            )

    def aggregate(weights: dict[tuple[int, int], float]) -> tuple[float, float]:
        estimate = 0.0
        influence = np.zeros(len(Y), dtype=float)
        for (g, t), weight in weights.items():
            treated, control, treated_mean, control_mean = cells[(g, t)]
            treated_change = Y[treated, t] - Y[treated, g - 1]
            control_change = Y[control, t] - Y[control, g - 1]
            estimate += weight * (treated_mean - control_mean)
            influence[treated] += weight * (treated_change - treated_mean) / int(treated.sum())
            influence[control] -= weight * (control_change - control_mean) / int(control.sum())

        variance = 0.0
        group_ids = [first_idx == g for g in cohorts]
        if n_never:
            group_ids.append(never)
        for group in group_ids:
            count = int(group.sum())
            if count < 2 or not np.any(influence[group]):
                continue
            variance += count * float(np.var(influence[group], ddof=1))
        return estimate, float(np.sqrt(variance))

    def cell(est_se: tuple[float, float], **keys: Any) -> dict[str, Any]:
        e, s = est_se
        lo, hi = _interval(e, s)
        return {**keys, "att": e, "se": s, "ci_low": lo, "ci_high": hi}

    for (g, t), (_, control, _, _) in cells.items():
        result = cell(
            aggregate({(g, t): 1.0}),
            cohort=periods[g],
            period=periods[t],
            post=bool(t >= g),
            n_controls=int(control.sum()),
        )
        group_time.append(result)

    post_cells = [(g, t) for g, t in cells if t >= g]
    if not post_cells:
        raise ValueError("No supported post-treatment cells have at least two comparison units")
    total = sum(sizes[g] for g, _ in post_cells)
    est, se = aggregate({(g, t): sizes[g] / total for g, t in post_cells})
    lo, hi = _interval(est, se)
    event_time = []
    for event in sorted({t - g for g, t in cells if t != g - 1}):
        event_cells = [(g, g + event) for g in cohorts if (g, g + event) in cells]
        mass = sum(sizes[g] for g, _ in event_cells)
        if mass:
            event_time.append(
                cell(
                    aggregate({c: sizes[c[0]] / mass for c in event_cells}),
                    event_time=event,
                    n_supported_cells=len(event_cells),
                )
            )
    cohort_att = []
    cohorts_without_post_support = []
    for g in cohorts:
        cohort_cells = [(g, t) for t in range(g, n_t) if (g, t) in cells]
        if not cohort_cells:
            cohorts_without_post_support.append(periods[g])
        else:
            cohort_att.append(
                cell(
                    aggregate({c: 1 / len(cohort_cells) for c in cohort_cells}),
                    cohort=periods[g],
                    n_units=sizes[g],
                    n_supported_periods=len(cohort_cells),
                )
            )
    return Estimate(
        "staggered_did",
        est,
        se,
        lo,
        hi,
        len(y),
        {
            "comparison_group": comparison_group,
            "n_units": int(len(Y)),
            "n_never_treated": n_never,
            "n_supported_post_cells": len(post_cells),
            "n_treated_unit_periods_supported": total,
            "unsupported_group_time_cells": unsupported,
            "cohorts_without_supported_post_periods": cohorts_without_post_support,
            "cohorts": cohort_att,
            "event_time": event_time,
            "group_time": group_time,
        },
    )


def overlap_by_group(
    df: pd.DataFrame, treatment: str, covariates: list[str], by: str, clip: float = 0.01
) -> dict[str, Any]:
    """Report within-group propensity support and clipped IPW weight diagnostics."""
    clip = _validate_clip(clip)
    t = _binary(df, treatment)
    if by not in df.columns:
        raise KeyError(f"Unknown column: {by}")
    values = df[by].to_numpy()
    levels = sorted({_py(v) for v in values})
    if len(levels) > 20:
        raise ValueError(f"{by} has {len(levels)} distinct values; use a segment with at most 20")
    raw_e = propensity_scores(df, treatment, covariates)
    e = np.clip(raw_e, clip, 1 - clip)
    weights = np.where(t == 1, 1 / e, 1 / (1 - e))

    def ess(group_weights: np.ndarray) -> float | None:
        if group_weights.size == 0:
            return None
        return float(group_weights.sum() ** 2 / np.square(group_weights).sum())

    groups = []
    for v in levels:
        m = values == v
        group_weights = weights[m]
        treated_weights = weights[m & (t == 1)]
        control_weights = weights[m & (t == 0)]

        groups.append(
            {
                "value": v,
                "n": int(m.sum()),
                "n_treated": int(t[m].sum()),
                "n_control": int((1 - t[m]).sum()),
                "treated_share": float(t[m].mean()),
                "propensity_min": float(raw_e[m].min()),
                "propensity_median": float(np.median(raw_e[m])),
                "propensity_max": float(raw_e[m].max()),
                "share_extreme_propensity": float(((raw_e[m] < 0.05) | (raw_e[m] > 0.95)).mean()),
                "clip": clip,
                "share_clipped_propensity": float(
                    ((raw_e[m] < clip) | (raw_e[m] > 1 - clip)).mean()
                ),
                "ess_treated": ess(treated_weights),
                "ess_control": ess(control_weights),
                "max_weight": float(group_weights.max()),
                "weight_cv": float(group_weights.std(ddof=0) / group_weights.mean()),
            }
        )
    return _round({"by": by, "covariates": list(covariates), "groups": groups})
