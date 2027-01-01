"""Model-robust standardization for cluster-randomized mean differences."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ClusterEstimand = Literal["cluster_average", "individual_average"]


@dataclass(frozen=True)
class ClusterStandardizationResult:
    """Marginal mean-difference estimate and delete-one-cluster jackknife interval."""

    estimate: float
    treated_mean: float
    control_mean: float
    standard_error: float | None
    confidence_lower: float | None
    confidence_upper: float | None
    confidence_level: float
    p_value: float | None
    clusters: int
    treated_clusters: int
    control_clusters: int
    observations: int
    cluster_size_min: int
    cluster_size_max: int
    cluster_size_cv: float
    leave_one_cluster_out_effect_min: float
    leave_one_cluster_out_effect_max: float
    leave_one_cluster_out_sign_reversal_count: int
    estimand: ClusterEstimand
    cluster_weight_source: str
    method: str
    inference_status: Literal["available", "degenerate_jackknife"]

    def to_dict(self) -> dict[str, str | float | int | None]:
        return asdict(self)


def _jackknife_variation_is_numerically_zero(
    estimate: float, deletion_estimates: np.ndarray
) -> bool:
    scale = max(abs(estimate), float(np.max(np.abs(deletion_estimates))))
    tolerance = 64 * np.finfo(float).eps * scale
    return float(np.ptp(deletion_estimates)) <= tolerance


def cluster_standardized_mean_difference(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    cluster: str,
    assignment_probability: str,
    *,
    covariates: tuple[str, ...] | list[str] = (),
    estimand: ClusterEstimand = "cluster_average",
    cluster_weight: str | None = None,
    confidence_level: float = 0.95,
) -> ClusterStandardizationResult:
    """Estimate a model-robust marginal mean difference in a cluster-randomized trial.

    The working outcome model is OLS on cluster means, with a treatment indicator
    and optional numeric baseline covariate means. For each treatment arm, the
    standardized prediction is corrected by the observed cluster residual divided
    by that cluster's known assignment probability. This correction makes the
    point estimator consistent under the stated randomized design even when the
    working mean model is misspecified.

    ``assignment_probability`` must name a column with the known probability of
    treatment assignment for each cluster. It is not estimated from outcomes.
    ``estimand="cluster_average"`` gives each cluster equal weight;
    ``estimand="individual_average"`` weights each cluster by its observed size
    unless ``cluster_weight`` names a positive, cluster-constant target-population
    weight. A fixed pre-treatment cluster size is a common target weight. The
    individual-average interpretation requires these weights to represent the
    same target population under both treatment assignments.
    Inference uses a delete-one-cluster jackknife and a t reference distribution
    with ``clusters - 1`` degrees of freedom.

    The function requires complete numeric outcomes and covariates, treatment
    assignment that is constant within each cluster, probabilities strictly
    between zero and one, and a full-rank working design in the full sample and
    every deletion. It does not fit GLM, GEE, or mixed models. It does not support
    missing outcomes, time-varying treatment, or model-based assignment
    probabilities.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("df must not contain duplicate column names")
    if not isinstance(covariates, (tuple, list)):
        raise ValueError("covariates must be a tuple or list of numeric column names")
    names = (treatment, outcome, cluster, assignment_probability, *covariates)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("all column names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("treatment, outcome, cluster, probability, and covariates must differ")
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise KeyError(f"Unknown columns: {missing}")
    if df[list(names)].isna().any().any():
        raise ValueError("treatment, outcome, cluster, probability, and covariates must not be missing")
    if estimand not in {"cluster_average", "individual_average"}:
        raise ValueError("estimand must be 'cluster_average' or 'individual_average'")
    if cluster_weight is not None and (
        not isinstance(cluster_weight, str) or not cluster_weight.strip()
    ):
        raise ValueError("cluster_weight must be a non-empty column name")
    if cluster_weight is not None and estimand != "individual_average":
        raise ValueError("cluster_weight is only supported with estimand='individual_average'")
    if cluster_weight is not None and cluster_weight in names:
        raise ValueError("cluster_weight must name a column separate from the model inputs")
    if cluster_weight is not None and cluster_weight not in df.columns:
        raise KeyError(f"Unknown cluster_weight column: {cluster_weight}")
    if cluster_weight is not None and df[cluster_weight].isna().any():
        raise ValueError("cluster_weight must not be missing")
    if isinstance(confidence_level, (bool, np.bool_)):
        raise ValueError("confidence_level must be finite and between 0 and 1")
    try:
        confidence_level = float(confidence_level)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence_level must be finite and between 0 and 1") from exc
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be finite and between 0 and 1")

    raw_treatment = df[treatment].to_numpy()
    if not np.isin(raw_treatment, (0, 1, False, True)).all():
        raise ValueError("treatment must contain only 0 and 1")
    try:
        cluster_codes, cluster_labels = pd.factorize(df[cluster], sort=False)
    except TypeError as exc:
        raise ValueError("cluster values must be hashable") from exc
    n_clusters = len(cluster_labels)
    if n_clusters < 4:
        raise ValueError("at least four clusters are required for the jackknife")

    treatment_values = raw_treatment.astype(np.int8)
    def numeric_column(name: str, label: str) -> np.ndarray:
        try:
            values = pd.to_numeric(df[name], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must contain only numeric values") from exc
        return values

    outcome_values = numeric_column(outcome, "outcome")
    probability_values = numeric_column(assignment_probability, "assignment probabilities")
    covariate_values = []
    for name in covariates:
        values = numeric_column(name, f"covariate {name!r}")
        if not np.isfinite(values).all():
            raise ValueError(f"covariate {name!r} must contain only finite numeric values")
        covariate_values.append(values)
    if not np.isfinite(outcome_values).all():
        raise ValueError("outcome must contain only finite numeric values")
    if not np.isfinite(probability_values).all() or np.any(
        (probability_values <= 0) | (probability_values >= 1)
    ):
        raise ValueError("assignment probabilities must be finite and strictly between 0 and 1")

    cluster_size = np.bincount(cluster_codes, minlength=n_clusters).astype(float)
    treatment_sum = np.bincount(
        cluster_codes, weights=treatment_values, minlength=n_clusters
    )
    if np.any((treatment_sum != 0) & (treatment_sum != cluster_size)):
        raise ValueError("treatment must be constant within each cluster")
    treatment_by_cluster = (treatment_sum > 0).astype(np.int8)

    probability_min = np.full(n_clusters, np.inf)
    probability_max = np.full(n_clusters, -np.inf)
    np.minimum.at(probability_min, cluster_codes, probability_values)
    np.maximum.at(probability_max, cluster_codes, probability_values)
    if not np.array_equal(probability_min, probability_max):
        raise ValueError("assignment probability must be constant within each cluster")
    probability_by_cluster = probability_min

    outcome_mean = np.bincount(
        cluster_codes, weights=outcome_values, minlength=n_clusters
    ) / cluster_size
    covariate_means = np.column_stack(
        [
            np.bincount(cluster_codes, weights=values, minlength=n_clusters) / cluster_size
            for values in covariate_values
        ]
    ) if covariate_values else np.empty((n_clusters, 0), dtype=float)
    if estimand == "individual_average":
        if cluster_weight is None:
            weights = cluster_size.copy()
            cluster_weight_source = "observed_row_count"
        else:
            raw_weights = df[cluster_weight].to_numpy()
            if any(isinstance(value, (bool, np.bool_)) for value in raw_weights):
                raise ValueError("cluster_weight must contain finite positive numeric values")
            try:
                values = pd.to_numeric(df[cluster_weight], errors="raise").to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("cluster_weight must contain finite positive numeric values") from exc
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError("cluster_weight must contain finite positive numeric values")
            weight_min = np.full(n_clusters, np.inf)
            weight_max = np.full(n_clusters, -np.inf)
            np.minimum.at(weight_min, cluster_codes, values)
            np.maximum.at(weight_max, cluster_codes, values)
            if not np.array_equal(weight_min, weight_max):
                raise ValueError("cluster_weight must be constant within each cluster")
            weights = weight_min
            cluster_weight_source = f"column:{cluster_weight}"
        weights = weights / weights.max()
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("cluster_weight range is too large to represent safely")
    else:
        weights = np.ones(n_clusters)
        cluster_weight_source = "equal_cluster"

    treated_clusters = int(treatment_by_cluster.sum())
    control_clusters = n_clusters - treated_clusters
    if treated_clusters < 2 or control_clusters < 2:
        raise ValueError("at least two treated and two control clusters are required")

    design_columns = 2 + len(covariates)
    if n_clusters - 1 < design_columns:
        raise ValueError("each jackknife deletion must retain more clusters than model columns")

    def estimate(mask: np.ndarray, deleted_label: object | None = None) -> tuple[float, float, float]:
        observed_treatment = treatment_by_cluster[mask]
        design = np.column_stack(
            (np.ones(int(mask.sum())), observed_treatment, covariate_means[mask])
        )
        if np.linalg.matrix_rank(design) != design_columns:
            context = "full sample" if deleted_label is None else f"deleting cluster {deleted_label!r}"
            raise ValueError(f"working outcome model is rank deficient when {context}")
        try:
            coefficients, *_ = np.linalg.lstsq(
                design, outcome_mean[mask], rcond=None
            )
        except np.linalg.LinAlgError as exc:
            context = "full sample" if deleted_label is None else f"deleting cluster {deleted_label!r}"
            raise ValueError(f"working outcome model failed when {context}") from exc
        counterfactual_zero = np.column_stack(
            (np.ones(int(mask.sum())), np.zeros(int(mask.sum())), covariate_means[mask])
        ) @ coefficients
        counterfactual_one = np.column_stack(
            (np.ones(int(mask.sum())), np.ones(int(mask.sum())), covariate_means[mask])
        ) @ coefficients
        outcomes = outcome_mean[mask]
        probabilities = probability_by_cluster[mask]
        local_weights = weights[mask]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mean_zero = np.average(
                counterfactual_zero
                + (observed_treatment == 0) * (outcomes - counterfactual_zero) / (1 - probabilities),
                weights=local_weights,
            )
            mean_one = np.average(
                counterfactual_one
                + (observed_treatment == 1) * (outcomes - counterfactual_one) / probabilities,
                weights=local_weights,
            )
        estimate_value = float(mean_one - mean_zero)
        if not np.isfinite([mean_zero, mean_one, estimate_value]).all():
            raise ValueError("standardized means and effect must be finite")
        return estimate_value, float(mean_one), float(mean_zero)

    full_mask = np.ones(n_clusters, dtype=bool)
    point_estimate, treated_mean, control_mean = estimate(full_mask)
    deletion_estimates = np.empty(n_clusters, dtype=float)
    for index, label in enumerate(cluster_labels):
        mask = full_mask.copy()
        mask[index] = False
        deletion_estimates[index] = estimate(mask, label)[0]

    # These summaries expose cluster-size imbalance and the spread of the
    # deletion estimates already used by the jackknife. They do not apply a
    # universal fragility threshold or expose raw cluster labels.
    estimate_sign = np.sign(point_estimate)
    # A zero deletion estimate has no direction. Count it as a loss of the
    # full-sample direction, but do not call it a reversal when the full
    # estimate itself is zero.
    sign_reversals = (
        int(np.count_nonzero(deletion_estimates * estimate_sign <= 0))
        if estimate_sign != 0
        else 0
    )
    mean_cluster_size = float(cluster_size.mean())
    cluster_size_cv = float(cluster_size.std(ddof=0) / mean_cluster_size)

    jackknife_center = float(deletion_estimates.mean())
    standard_error = float(
        math.sqrt(
            (n_clusters - 1)
            / n_clusters
            * np.square(deletion_estimates - jackknife_center).sum()
        )
    )
    degrees_of_freedom = n_clusters - 1
    critical_value = float(student_t.ppf((1 + confidence_level) / 2, degrees_of_freedom))
    if _jackknife_variation_is_numerically_zero(point_estimate, deletion_estimates):
        # The delete-one-cluster replicates contain no variation from which to
        # estimate uncertainty. Returning a zero-width interval or p=0 would
        # convert a degenerate jackknife into false evidence.
        reported_standard_error = None
        confidence_lower = None
        confidence_upper = None
        p_value = None
        inference_status: Literal["available", "degenerate_jackknife"] = "degenerate_jackknife"
    else:
        reported_standard_error = standard_error
        confidence_lower = point_estimate - critical_value * standard_error
        confidence_upper = point_estimate + critical_value * standard_error
        p_value = float(
            2 * student_t.sf(abs(point_estimate / standard_error), degrees_of_freedom)
        )
        inference_status = "available"
    inference_values = [standard_error, critical_value]
    if confidence_lower is not None and confidence_upper is not None and p_value is not None:
        inference_values.extend([confidence_lower, confidence_upper, p_value])
    if not np.isfinite(inference_values).all():
        raise ValueError("jackknife inference must produce finite values")

    return ClusterStandardizationResult(
        estimate=point_estimate,
        treated_mean=treated_mean,
        control_mean=control_mean,
        standard_error=reported_standard_error,
        confidence_lower=None if confidence_lower is None else float(confidence_lower),
        confidence_upper=None if confidence_upper is None else float(confidence_upper),
        confidence_level=confidence_level,
        p_value=p_value,
        clusters=n_clusters,
        treated_clusters=treated_clusters,
        control_clusters=control_clusters,
        observations=len(df),
        cluster_size_min=int(cluster_size.min()),
        cluster_size_max=int(cluster_size.max()),
        cluster_size_cv=cluster_size_cv,
        leave_one_cluster_out_effect_min=float(deletion_estimates.min()),
        leave_one_cluster_out_effect_max=float(deletion_estimates.max()),
        leave_one_cluster_out_sign_reversal_count=sign_reversals,
        estimand=estimand,
        cluster_weight_source=cluster_weight_source,
        method="cluster-mean OLS standardization with delete-one-cluster jackknife",
        inference_status=inference_status,
    )
