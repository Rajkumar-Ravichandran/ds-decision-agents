"""Deterministic statistics for A/B test analysis.

Every function returns plain numbers in a dict. Thresholded facts (a CI excluding a margin) may be
reported as booleans, but nothing here returns a decision; deciding is the caller's job.
"""

from __future__ import annotations

import math
from itertools import combinations, product
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep

from .limits import MAX_BINOMIAL_COUNT

MAX_PLANNED_CLUSTER_SIZE = 1_000_000
MAX_PLANNED_CLUSTERS_PER_ARM = 1_048_576
MAX_CLUSTER_SENSITIVITY_VALUES = 10


class ClusterPlanningLimitError(ValueError):
    """The requested design requires more clusters than the planner can calculate safely."""


def _z(q: float) -> float:
    return float(stats.norm.ppf(q))


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def required_sample_size(
    baseline_mean: float, sd: float, mde_relative: float, alpha: float = 0.05, power: float = 0.8
) -> dict[str, Any]:
    """Users per arm for a two-sided two-sample test of means (normal approximation)."""
    _validate_design_inputs(baseline_mean, sd, mde_relative, alpha, power)
    delta = abs(baseline_mean * mde_relative)
    if not math.isfinite(delta) or delta == 0:
        raise ValueError("absolute effect size must be finite and non-zero")
    z_sum = _z(1 - alpha / 2) + _z(power)
    try:
        standardized_effect = z_sum * (sd / delta)
        n = 2 * standardized_effect**2
    except OverflowError as error:
        raise ValueError("required sample size is outside the numeric range") from error
    if not math.isfinite(n):
        raise ValueError("required sample size is outside the numeric range")
    return {
        "n_per_arm": max(2, math.ceil(n)),
        "delta_absolute": delta,
        "mde_relative": mde_relative,
        "sd": sd,
        "alpha": alpha,
        "power": power,
    }


def achieved_power(
    n_per_arm: int, baseline_mean: float, sd: float, mde_relative: float, alpha: float = 0.05
) -> float:
    if isinstance(n_per_arm, bool) or not isinstance(n_per_arm, Integral) or n_per_arm < 2:
        raise ValueError("n_per_arm must be an integer of at least two")
    _validate_design_inputs(baseline_mean, sd, mde_relative, alpha, 0.8)
    shift = abs(baseline_mean * mde_relative) / (sd * math.sqrt(2 / n_per_arm))
    crit = _z(1 - alpha / 2)
    return float(stats.norm.cdf(shift - crit) + stats.norm.cdf(-shift - crit))


def achieved_cluster_power(
    clusters_per_arm: int,
    baseline_mean: float,
    sd: float,
    mde_relative: float,
    cluster_size: int,
    icc: float,
    alpha: float = 0.05,
) -> float:
    """Power for a balanced cluster-mean t test with equal cluster sizes."""
    _validate_cluster_power_inputs(
        baseline_mean, sd, mde_relative, cluster_size, icc, alpha, 0.8
    )
    cluster_size = int(cluster_size)
    if (
        isinstance(clusters_per_arm, bool)
        or not isinstance(clusters_per_arm, Integral)
        or clusters_per_arm < 2
        or clusters_per_arm > MAX_PLANNED_CLUSTERS_PER_ARM
    ):
        raise ValueError(
            "clusters_per_arm must be an integer from 2 through "
            f"{MAX_PLANNED_CLUSTERS_PER_ARM}"
        )
    delta = abs(baseline_mean * mde_relative)
    if not math.isfinite(delta) or delta == 0:
        raise ValueError("absolute effect size must be finite and non-zero")
    cluster_sd = sd * math.sqrt(icc + (1 - icc) / cluster_size)
    degrees_freedom = 2 * int(clusters_per_arm) - 2
    standard_error = cluster_sd * math.sqrt(2 / int(clusters_per_arm))
    if standard_error == 0:
        return 1.0
    noncentrality = delta / standard_error
    if not math.isfinite(noncentrality) or noncentrality > 1_000_000:
        return 1.0
    critical = stats.t.ppf(1 - alpha / 2, degrees_freedom)
    return float(
        stats.nct.sf(critical, degrees_freedom, noncentrality)
        + stats.nct.cdf(-critical, degrees_freedom, noncentrality)
    )


def required_clusters_per_arm(
    baseline_mean: float,
    sd: float,
    mde_relative: float,
    cluster_size: int,
    icc: float,
    alpha: float = 0.05,
    power: float = 0.8,
    participant_retention: float = 1.0,
) -> dict[str, Any]:
    """Plan a balanced two-arm cluster-mean t test with equal cluster sizes.

    The outcome is continuous. ``sd`` is the individual-level standard deviation, and
    ``icc`` is the within-cluster intraclass correlation. The calculation uses a
    noncentral t distribution with ``2 * clusters_per_arm - 2`` degrees of freedom.
    """
    _validate_cluster_power_inputs(
        baseline_mean, sd, mde_relative, cluster_size, icc, alpha, power
    )
    _validate_participant_retention(participant_retention)
    cluster_size = int(cluster_size)
    if participant_retention < cluster_size / MAX_PLANNED_CLUSTER_SIZE:
        raise ClusterPlanningLimitError(
            "participant_retention requires an enrollment cluster size above "
            f"{MAX_PLANNED_CLUSTER_SIZE}"
        )
    enrollment_cluster_size = math.ceil(cluster_size / participant_retention)
    if enrollment_cluster_size > MAX_PLANNED_CLUSTER_SIZE:
        raise ClusterPlanningLimitError(
            "participant_retention requires an enrollment cluster size above "
            f"{MAX_PLANNED_CLUSTER_SIZE}"
        )
    delta = abs(baseline_mean * mde_relative)
    if not math.isfinite(delta) or delta == 0:
        raise ValueError("absolute effect size must be finite and non-zero")

    def reaches_target(clusters: int) -> bool:
        return achieved_cluster_power(
            clusters, baseline_mean, sd, mde_relative, cluster_size, icc, alpha
        ) >= power

    if reaches_target(2):
        required = 2
    else:
        lower, upper = 2, 4
        while not reaches_target(upper):
            lower, upper = upper, upper * 2
            if upper > MAX_PLANNED_CLUSTERS_PER_ARM:
                raise ClusterPlanningLimitError(
                    "required cluster count exceeds the supported planning limit"
                )
        while lower + 1 < upper:
            middle = (lower + upper) // 2
            if reaches_target(middle):
                upper = middle
            else:
                lower = middle
        required = upper

    cluster_sd = sd * math.sqrt(icc + (1 - icc) / cluster_size)
    return {
        "analysis_unit": "cluster",
        "test": "two-sided equal-variance cluster-mean t test",
        "estimand": "unweighted difference in mean cluster outcomes",
        "clusters_per_arm": required,
        "total_clusters": 2 * required,
        "cluster_size": cluster_size,
        "individuals_per_arm": required * cluster_size,
        "total_individuals": 2 * required * cluster_size,
        "participant_retention": participant_retention,
        "enrollment_cluster_size": enrollment_cluster_size,
        "expected_retained_cluster_size": enrollment_cluster_size * participant_retention,
        "enrollment_individuals_per_arm": required * enrollment_cluster_size,
        "total_enrollment_individuals": 2 * required * enrollment_cluster_size,
        "individual_sd": sd,
        "cluster_mean_sd": cluster_sd,
        "icc": icc,
        "design_effect": 1 + (cluster_size - 1) * icc,
        "mde_relative": mde_relative,
        "mde_absolute": delta,
        "alpha": alpha,
        "target_power": power,
        "achieved_power": achieved_cluster_power(
            required, baseline_mean, sd, mde_relative, cluster_size, icc, alpha
        ),
        "degrees_freedom": 2 * required - 2,
    }


def cluster_power_sensitivity(
    baseline_mean: float,
    sd: float,
    mde_relative: float,
    cluster_sizes: list[int] | tuple[int, ...],
    iccs: list[float] | tuple[float, ...],
    alpha: float = 0.05,
    power: float = 0.8,
) -> dict[str, Any]:
    """Compare equal-size cluster plans across a bounded cluster-size and ICC grid."""
    if not isinstance(cluster_sizes, (list, tuple)) or not cluster_sizes:
        raise ValueError("cluster_sizes must be a non-empty list or tuple")
    if not isinstance(iccs, (list, tuple)) or not iccs:
        raise ValueError("iccs must be a non-empty list or tuple")
    if len(cluster_sizes) > MAX_CLUSTER_SENSITIVITY_VALUES:
        raise ValueError(
            f"cluster_sizes must contain at most {MAX_CLUSTER_SENSITIVITY_VALUES} values"
        )
    if len(iccs) > MAX_CLUSTER_SENSITIVITY_VALUES:
        raise ValueError(f"iccs must contain at most {MAX_CLUSTER_SENSITIVITY_VALUES} values")
    if any(
        isinstance(size, bool)
        or not isinstance(size, Integral)
        or not 1 <= size <= MAX_PLANNED_CLUSTER_SIZE
        for size in cluster_sizes
    ):
        raise ValueError(
            f"each cluster size must be an integer from 1 through {MAX_PLANNED_CLUSTER_SIZE}"
        )
    if any(not _is_finite_real(icc) or not 0 <= icc <= 1 for icc in iccs):
        raise ValueError("each ICC must be a finite number between 0 and 1")
    normalized_sizes = [int(size) for size in cluster_sizes]
    normalized_iccs = [float(icc) for icc in iccs]
    if len(set(normalized_sizes)) != len(normalized_sizes):
        raise ValueError("cluster_sizes must not contain duplicates")
    if len(set(normalized_iccs)) != len(normalized_iccs):
        raise ValueError("iccs must not contain duplicates")

    scenarios: list[dict[str, Any]] = []
    for cluster_size, icc in product(normalized_sizes, normalized_iccs):
        try:
            plan = required_clusters_per_arm(
                baseline_mean, sd, mde_relative, cluster_size, icc, alpha, power
            )
        except ClusterPlanningLimitError as exc:
            scenarios.append(
                {
                    "cluster_size": cluster_size,
                    "icc": icc,
                    "status": "exceeds_planning_limit",
                    "reason": str(exc),
                }
            )
            continue
        scenarios.append(
            {
                "cluster_size": cluster_size,
                "icc": icc,
                "status": "planned",
                "clusters_per_arm": plan["clusters_per_arm"],
                "total_clusters": plan["total_clusters"],
                "total_individuals": plan["total_individuals"],
                "cluster_mean_sd": plan["cluster_mean_sd"],
                "design_effect": plan["design_effect"],
                "achieved_power": plan["achieved_power"],
            }
        )

    planned = [item for item in scenarios if item["status"] == "planned"]
    if not planned:
        raise ClusterPlanningLimitError("all scenarios exceed the supported planning limit")
    maximum_cluster_count = max(planned, key=lambda item: item["clusters_per_arm"])
    minimum_participant_count = min(planned, key=lambda item: item["total_individuals"])
    return {
        "analysis_unit": "cluster",
        "test": "two-sided equal-variance cluster-mean t test",
        "estimand": "unweighted difference in mean cluster outcomes",
        "alpha": alpha,
        "target_power": power,
        "scenario_count": len(scenarios),
        "feasible_scenario_count": len(planned),
        "scenarios": scenarios,
        "maximum_cluster_count_scenario": maximum_cluster_count,
        "minimum_participant_count_scenario": minimum_participant_count,
    }


def _validate_cluster_power_inputs(
    baseline_mean: float,
    sd: float,
    mde_relative: float,
    cluster_size: int,
    icc: float,
    alpha: float,
    power: float,
) -> None:
    _validate_design_inputs(baseline_mean, sd, mde_relative, alpha, power)
    if (
        isinstance(cluster_size, bool)
        or not isinstance(cluster_size, Integral)
        or cluster_size < 1
    ):
        raise ValueError("cluster_size must be a positive integer")
    if cluster_size > MAX_PLANNED_CLUSTER_SIZE:
        raise ValueError(f"cluster_size must be at most {MAX_PLANNED_CLUSTER_SIZE}")
    if not _is_finite_real(icc) or not 0 <= icc <= 1:
        raise ValueError("icc must be a finite number between 0 and 1")


def _validate_participant_retention(participant_retention: float) -> None:
    if (
        not _is_finite_real(participant_retention)
        or not 0 < participant_retention <= 1
    ):
        raise ValueError("participant_retention must be a finite number greater than 0 and at most 1")


def _validate_design_inputs(
    baseline_mean: float, sd: float, mde_relative: float, alpha: float, power: float
) -> None:
    values = {
        "baseline_mean": baseline_mean,
        "sd": sd,
        "mde_relative": mde_relative,
        "alpha": alpha,
        "power": power,
    }
    for name, value in values.items():
        if not _is_finite_real(value):
            raise ValueError(f"{name} must be a finite number")
    if baseline_mean == 0:
        raise ValueError("baseline_mean must not be zero for a relative effect size")
    if sd <= 0:
        raise ValueError("sd must be greater than zero")
    if mde_relative <= 0:
        raise ValueError("mde_relative must be greater than zero")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")


def srm_test(observed: list[int], expected_shares: list[float]) -> dict[str, Any]:
    """Chi-square goodness of fit of arm counts against the planned allocation."""
    if not isinstance(observed, (list, tuple)) or not isinstance(expected_shares, (list, tuple)):
        raise ValueError("observed counts and expected shares must be lists or tuples")
    if len(observed) < 2 or len(observed) != len(expected_shares):
        raise ValueError(
            "observed counts and expected shares must have the same length of at least two"
        )
    if any(
        isinstance(value, bool) or not isinstance(value, Integral) or value < 0
        for value in observed
    ):
        raise ValueError("observed counts must be non-negative integers")
    if any(not _is_finite_real(value) or value <= 0 for value in expected_shares):
        raise ValueError("expected shares must be finite positive numbers")
    obs = np.asarray(observed, dtype=float)
    shares = np.asarray(expected_shares, dtype=float)
    shares = shares / shares.sum()
    n = obs.sum()
    if n <= 0:
        raise ValueError("observed counts must have a positive total")
    expected = n * shares
    chi2 = float(((obs - expected) ** 2 / expected).sum())
    df = len(obs) - 1
    return {
        "n": int(n),
        "observed": [int(x) for x in obs],
        "observed_shares": [float(x) for x in obs / n] if n else [0.0] * len(obs),
        "expected_shares": [float(x) for x in shares],
        "chi2": chi2,
        "df": df,
        "p_value": float(stats.chi2.sf(chi2, df)),
    }


def welch_ttest(control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Difference in means (treatment - control) with a Welch t-test and CI."""
    c, t = np.asarray(control, dtype=float), np.asarray(treatment, dtype=float)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if c.ndim != 1 or t.ndim != 1:
        raise ValueError("control and treatment samples must be one-dimensional")
    nc, nt = len(c), len(t)
    if nc < 2 or nt < 2:
        raise ValueError("Welch's t-test needs at least two observations in each arm")
    if not np.isfinite(c).all() or not np.isfinite(t).all():
        raise ValueError("control and treatment samples must contain only finite values")
    mc, mt = float(c.mean()), float(t.mean())
    vc, vt = float(c.var(ddof=1)) / nc, float(t.var(ddof=1)) / nt
    se = math.sqrt(vc + vt)
    if se == 0:
        raise ValueError("Welch's t-test is undefined when both arms have zero variance")
    diff = mt - mc
    df = (vc + vt) ** 2 / (vc**2 / (nc - 1) + vt**2 / (nt - 1))
    tstat = diff / se
    p = float(2 * stats.t.sf(abs(tstat), df))
    half = float(stats.t.ppf(1 - alpha / 2, df)) * se
    return {
        "n_control": nc,
        "n_treatment": nt,
        "mean_control": mc,
        "mean_treatment": mt,
        "diff": diff,
        "se": se,
        "df": float(df),
        "t": float(tstat),
        "p_value": p,
        "ci_low": diff - half,
        "ci_high": diff + half,
        "relative_lift": diff / mc if mc else float("nan"),
        "relative_ci_low": (diff - half) / mc if mc else float("nan"),
        "relative_ci_high": (diff + half) / mc if mc else float("nan"),
        "alpha": alpha,
    }


def cluster_randomized_ttest(
    data: pd.DataFrame,
    outcome: str,
    cluster: str,
    treatment: str,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare cluster means when each cluster was randomized as one unit.

    The estimand is the difference between the unweighted mean outcome of treatment
    clusters and control clusters. Clusters, not rows, are the independent observations.
    This does not estimate a person-weighted effect for clusters of unequal size.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    columns = (outcome, cluster, treatment)
    missing = [name for name in columns if name not in data.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    sample = data.loc[:, list(columns)].copy()
    if sample.isna().any().any():
        raise ValueError("outcome, cluster, and treatment values must not be missing")
    if not np.isfinite(pd.to_numeric(sample[outcome], errors="coerce")).all():
        raise ValueError("outcome values must be finite numbers")
    arms = sample.groupby(cluster, sort=False)[treatment].nunique()
    if (arms != 1).any():
        raise ValueError("each cluster must have exactly one treatment assignment")
    if sample[treatment].nunique() != 2:
        raise ValueError("treatment must contain exactly two arms")
    sample[outcome] = pd.to_numeric(sample[outcome], errors="raise").astype(float)
    cluster_means = sample.groupby([cluster, treatment], sort=False, as_index=False).agg(
        cluster_mean=(outcome, "mean"), cluster_size=(outcome, "size")
    )
    control_arm, treatment_arm = cluster_means[treatment].drop_duplicates().tolist()
    control = cluster_means.loc[cluster_means[treatment] == control_arm, "cluster_mean"].to_numpy()
    treated = cluster_means.loc[
        cluster_means[treatment] == treatment_arm, "cluster_mean"
    ].to_numpy()
    result = welch_ttest(control, treated, alpha)
    result.update(
        analysis_unit="cluster",
        estimand="unweighted difference in mean cluster outcomes",
        control_arm=control_arm,
        treatment_arm=treatment_arm,
        rows_control=int(sample[treatment].eq(control_arm).sum()),
        rows_treatment=int(sample[treatment].eq(treatment_arm).sum()),
        mean_cluster_size_control=float(
            cluster_means.loc[cluster_means[treatment] == control_arm, "cluster_size"].mean()
        ),
        mean_cluster_size_treatment=float(
            cluster_means.loc[cluster_means[treatment] == treatment_arm, "cluster_size"].mean()
        ),
    )
    return result


def complete_randomization_test(
    data: pd.DataFrame,
    outcome: str,
    cluster: str,
    treatment: str,
    alpha: float = 0.05,
    max_assignments: int = 100_000,
    block: str | None = None,
    estimand: str = "cluster_average",
    treatment_arm: Any | None = None,
) -> dict[str, Any]:
    """Exact Fisher test for complete or blocked two-arm cluster randomization.

    Without ``block``, the test enumerates assignments with the observed treated-cluster count.
    With ``block``, it preserves each block's treated-cluster count. ``cluster_average`` uses a
    block-size-weighted difference in mean cluster outcomes. ``participant_average`` uses a
    Horvitz-Thompson statistic with the assignment probability in each block. The p-value tests
    the sharp null that treatment has no effect on any participant. Set ``treatment_arm`` when
    labels are not ``control``/``treatment`` or ``0``/``1``. It is not valid for paired or
    rerandomized assignments.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if (
        isinstance(max_assignments, bool)
        or not isinstance(max_assignments, Integral)
        or max_assignments < 1
    ):
        raise ValueError("max_assignments must be a positive integer")
    if not isinstance(estimand, str) or estimand not in {
        "cluster_average",
        "participant_average",
    }:
        raise ValueError("estimand must be 'cluster_average' or 'participant_average'")
    columns = (outcome, cluster, treatment) + ((block,) if block is not None else ())
    missing = [name for name in columns if name not in data.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    sample = data.loc[:, list(columns)].copy()
    if sample.isna().any().any():
        raise ValueError("outcome, cluster, and treatment values must not be missing")
    numeric = pd.to_numeric(sample[outcome], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("outcome values must be finite numbers")
    arms = sample.groupby(cluster, sort=False)[treatment].nunique()
    if (arms != 1).any():
        raise ValueError("each cluster must have exactly one treatment assignment")
    if block is not None and (sample.groupby(cluster, sort=False)[block].nunique() != 1).any():
        raise ValueError("each cluster must belong to exactly one block")
    sample[outcome] = numeric
    group_columns = [cluster] + ([block] if block is not None else []) + [treatment]
    summaries = sample.groupby(group_columns, sort=False, as_index=False).agg(
        cluster_mean=(outcome, "mean"), cluster_size=(outcome, "size")
    )
    arm_labels = summaries[treatment].drop_duplicates().tolist()
    if len(arm_labels) != 2:
        raise ValueError("treatment must contain exactly two arms")
    if treatment_arm is None:
        if set(arm_labels) == {"control", "treatment"}:
            treatment_arm = "treatment"
        elif set(arm_labels) == {0, 1}:
            treatment_arm = 1
        elif estimand == "participant_average":
            raise ValueError(
                "set treatment_arm when using participant_average with non-standard arm labels"
            )
        else:
            treatment_arm = arm_labels[1]
    elif treatment_arm not in arm_labels:
        raise ValueError("treatment_arm must match one observed treatment value")
    observed_treatment = treatment_arm
    observed_control = next(label for label in arm_labels if label != observed_treatment)
    outcomes = summaries["cluster_mean"].to_numpy(dtype=float)
    cluster_sizes = summaries["cluster_size"].to_numpy(dtype=float)
    treatment_mask = summaries[treatment].eq(observed_treatment).to_numpy()
    treated_count = int(treatment_mask.sum())
    cluster_count = len(outcomes)
    if treated_count == 0 or treated_count == cluster_count:
        raise ValueError("complete randomization must assign clusters to both arms")
    assignment_probabilities = np.empty(cluster_count, dtype=float)
    if block is None:
        blocks = [(np.arange(cluster_count), treated_count)]
        assignment_probabilities.fill(treated_count / cluster_count)
    else:
        blocks = []
        for value in summaries[block].drop_duplicates().tolist():
            indices = np.flatnonzero(summaries[block].eq(value).to_numpy())
            block_treated_count = int(treatment_mask[indices].sum())
            if block_treated_count == 0 or block_treated_count == len(indices):
                raise ValueError("each block must contain at least one cluster in each arm")
            blocks.append((indices, block_treated_count))
            assignment_probabilities[indices] = block_treated_count / len(indices)
    assignment_count = math.prod(
        math.comb(len(indices), block_treated_count) for indices, block_treated_count in blocks
    )
    if assignment_count > max_assignments:
        raise ValueError(
            f"exact test needs {assignment_count} assignments, above max_assignments={max_assignments}"
        )

    def statistic(assignment: np.ndarray) -> float:
        if estimand == "participant_average":
            treated_total = np.sum(
                outcomes[assignment]
                * cluster_sizes[assignment]
                / assignment_probabilities[assignment]
            )
            control_total = np.sum(
                outcomes[~assignment]
                * cluster_sizes[~assignment]
                / (1 - assignment_probabilities[~assignment])
            )
            return float((treated_total - control_total) / cluster_sizes.sum())
        return float(
            sum(
                float(
                    outcomes[indices][assignment[indices]].mean()
                    - outcomes[indices][~assignment[indices]].mean()
                )
                * len(indices)
                / cluster_count
                for indices, _ in blocks
            )
        )

    observed_diff = statistic(treatment_mask)
    extreme = 0
    assignment_options = [
        combinations(indices.tolist(), block_treated_count)
        for indices, block_treated_count in blocks
    ]
    for selected_by_block in product(*assignment_options):
        permuted_treatment = np.zeros(cluster_count, dtype=bool)
        for selected in selected_by_block:
            permuted_treatment[list(selected)] = True
        difference = statistic(permuted_treatment)
        if abs(difference) >= abs(observed_diff) - 1e-12:
            extreme += 1
    return {
        "test": "exact Fisher randomization test",
        "assignment_design": (
            "complete randomization with fixed treated cluster count"
            if block is None
            else "blocked randomization with fixed treated count per block"
        ),
        "null_hypothesis": (
            "sharp null: zero treatment effect for every participant"
            if estimand == "participant_average"
            else "sharp null: zero treatment effect for every cluster"
        ),
        "randomization_unit": "cluster",
        "analysis_unit": "cluster",
        "estimand": estimand,
        "estimand_statistic": (
            "Horvitz-Thompson participant-average treatment effect"
            if estimand == "participant_average"
            else "unweighted difference in mean cluster outcomes"
        ),
        "control_arm": observed_control,
        "treatment_arm": observed_treatment,
        "n_clusters": cluster_count,
        "n_treated_clusters": treated_count,
        "n_control_clusters": cluster_count - treated_count,
        "n_participants": int(cluster_sizes.sum()),
        "n_treated_participants": int(cluster_sizes[treatment_mask].sum()),
        "n_control_participants": int(cluster_sizes[~treatment_mask].sum()),
        "treatment_assignment_probability_min": float(assignment_probabilities.min()),
        "treatment_assignment_probability_max": float(assignment_probabilities.max()),
        "block_column": block,
        "n_blocks": len(blocks) if block is not None else None,
        "assignments_enumerated": assignment_count,
        "diff": observed_diff,
        "p_value": extreme / assignment_count,
        "alpha": alpha,
    }


def two_proportion_ztest(
    successes_c: int, n_c: int, successes_t: int, n_t: int, alpha: float = 0.05
) -> dict[str, Any]:
    """Pooled z-test for p_t - p_c with a Newcombe-Wilson confidence interval."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    counts = (successes_c, n_c, successes_t, n_t)
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in counts):
        raise ValueError("success counts and sample sizes must be integers")
    if n_c <= 0 or n_t <= 0:
        raise ValueError("each arm must have at least one observation")
    if not 0 <= successes_c <= n_c or not 0 <= successes_t <= n_t:
        raise ValueError("success counts must be between zero and the arm sample size")
    pc, pt = successes_c / n_c, successes_t / n_t
    pooled = (successes_c + successes_t) / (n_c + n_t)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    se = math.sqrt(pc * (1 - pc) / n_c + pt * (1 - pt) / n_t)
    diff = pt - pc
    z = diff / se_pooled if se_pooled > 0 else 0.0
    ci_low, ci_high = confint_proportions_2indep(
        successes_t, n_t, successes_c, n_c, method="newcomb", alpha=alpha
    )
    return {
        "n_control": n_c,
        "n_treatment": n_t,
        "rate_control": pc,
        "rate_treatment": pt,
        "diff": diff,
        "se": se,
        "z": z,
        "p_value": float(2 * stats.norm.sf(abs(z))),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "relative_lift": diff / pc if pc else float("nan"),
        "alpha": alpha,
    }


def planned_look_bernoulli_difference(
    control_successes: int,
    control_n: int,
    treatment_successes: int,
    treatment_n: int,
    look_number: int,
    planned_looks: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Return a Bonferroni-adjusted exact interval at one preregistered binary-outcome look.

    The Clopper-Pearson intervals for both arm rates use alpha / (2 * planned_looks).
    Bonferroni therefore gives at least 1-alpha simultaneous coverage for the treatment
    risk difference across both arms and every one of the preregistered looks. The sample
    sizes for each look must be fixed before outcomes are inspected. Stopping at a planned
    look is allowed; adding looks or changing the schedule after seeing outcomes is not.
    """
    counts = {
        "control_successes": control_successes,
        "control_n": control_n,
        "treatment_successes": treatment_successes,
        "treatment_n": treatment_n,
        "look_number": look_number,
        "planned_looks": planned_looks,
    }
    for name, value in counts.items():
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer")
        if value > MAX_BINOMIAL_COUNT:
            raise ValueError(f"{name} must not exceed {MAX_BINOMIAL_COUNT}")
    if control_n < 1 or treatment_n < 1:
        raise ValueError("each arm must have at least one observation")
    if not 0 <= control_successes <= control_n:
        raise ValueError("control_successes must be between zero and control_n")
    if not 0 <= treatment_successes <= treatment_n:
        raise ValueError("treatment_successes must be between zero and treatment_n")
    if planned_looks < 1:
        raise ValueError("planned_looks must be at least one")
    if not 1 <= look_number <= planned_looks:
        raise ValueError("look_number must be between one and planned_looks")
    if not _is_finite_real(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be a finite number between zero and one")

    arm_alpha = alpha / (2 * planned_looks)
    tail = arm_alpha / 2

    def clopper_pearson(successes: int, n: int) -> tuple[float, float]:
        lower = (
            0.0
            if successes == 0
            else float(stats.beta.ppf(tail, successes, n - successes + 1))
        )
        upper = (
            1.0
            if successes == n
            else float(stats.beta.ppf(1 - tail, successes + 1, n - successes))
        )
        return lower, upper

    control_lower, control_upper = clopper_pearson(control_successes, control_n)
    treatment_lower, treatment_upper = clopper_pearson(treatment_successes, treatment_n)
    estimate = treatment_successes / treatment_n - control_successes / control_n
    lower = treatment_lower - control_upper
    upper = treatment_upper - control_lower
    direction = "positive" if lower > 0 else "negative" if upper < 0 else "inconclusive"
    return {
        "estimand": "treatment-minus-control difference in Bernoulli success probability",
        "control_n": int(control_n),
        "control_successes": int(control_successes),
        "control_rate": control_successes / control_n,
        "treatment_n": int(treatment_n),
        "treatment_successes": int(treatment_successes),
        "treatment_rate": treatment_successes / treatment_n,
        "control_rate_interval": {
            "lower": control_lower,
            "upper": control_upper,
        },
        "treatment_rate_interval": {
            "lower": treatment_lower,
            "upper": treatment_upper,
        },
        "estimate": estimate,
        "confidence_level": 1 - alpha,
        "lower_bound": lower,
        "upper_bound": upper,
        "look_number": int(look_number),
        "planned_looks": int(planned_looks),
        "alpha_per_arm_per_look": arm_alpha,
        "zero_excluded": direction != "inconclusive",
        "direction": direction,
        "method": "Bonferroni-adjusted Clopper-Pearson arm intervals",
        "coverage_scope": "both arm rates across all preregistered looks",
    }


def cuped(
    y_control: np.ndarray,
    x_control: np.ndarray,
    y_treatment: np.ndarray,
    x_treatment: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """CUPED: Welch test on y - theta * (x - mean(x)), theta pooled over both arms."""
    yc, xc = np.asarray(y_control, float), np.asarray(x_control, float)
    yt, xt = np.asarray(y_treatment, float), np.asarray(x_treatment, float)
    if yc.ndim != 1 or yt.ndim != 1 or xc.ndim != 1 or xt.ndim != 1:
        raise ValueError("CUPED samples must be one-dimensional")
    if len(yc) != len(xc) or len(yt) != len(xt):
        raise ValueError("each CUPED outcome sample must match its covariate sample")
    if len(yc) < 2 or len(yt) < 2:
        raise ValueError("CUPED needs at least two observations in each arm")
    if not all(np.isfinite(sample).all() for sample in (yc, xc, yt, xt)):
        raise ValueError("CUPED samples must contain only finite values")
    x, y = np.concatenate([xc, xt]), np.concatenate([yc, yt])
    x_variance = float(x.var(ddof=1))
    if x_variance == 0:
        raise ValueError("CUPED covariate must have non-zero variance")
    theta = float(np.cov(x, y, ddof=1)[0, 1] / x_variance)
    xbar = float(x.mean())
    adj_c, adj_t = yc - theta * (xc - xbar), yt - theta * (xt - xbar)
    out = welch_ttest(adj_c, adj_t, alpha)
    # Relative lift is against the unadjusted control mean, which is what stakeholders read.
    mc = float(yc.mean())
    out.update(
        mean_control=mc,
        mean_treatment=float(yt.mean()),
        relative_lift=out["diff"] / mc,
        relative_ci_low=out["ci_low"] / mc,
        relative_ci_high=out["ci_high"] / mc,
        theta=theta,
        variance_reduction=float(1 - np.concatenate([adj_c, adj_t]).var() / y.var()),
    )
    return out


def non_inferiority(
    control: np.ndarray,
    treatment: np.ndarray,
    margin: float,
    alpha: float = 0.05,
    binary: bool = False,
    higher_is_worse: bool = True,
) -> dict[str, Any]:
    """One-sided check that the degradation (worse-direction difference) stays below `margin`.

    `degradation` is treatment - control oriented so positive means worse. The metric is
    non-inferior when the one-sided (1 - alpha) upper bound on degradation is below the margin.
    """
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not _is_finite_real(margin) or margin < 0:
        raise ValueError("margin must be finite and non-negative")
    if c.ndim != 1 or t.ndim != 1:
        raise ValueError("control and treatment samples must be one-dimensional")
    if len(c) < 2 or len(t) < 2:
        raise ValueError("each arm must contain at least two observations")
    if not np.isfinite(c).all() or not np.isfinite(t).all():
        raise ValueError("control and treatment samples must contain only finite values")
    if binary and (not np.isin(c, [0, 1]).all() or not np.isin(t, [0, 1]).all()):
        raise ValueError("binary samples must contain only zero or one")
    if binary:
        pc, pt = c.mean(), t.mean()
        se = math.sqrt(pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t))
    else:
        se = math.sqrt(c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))
    sign = 1.0 if higher_is_worse else -1.0
    degradation = sign * float(t.mean() - c.mean())
    upper = degradation + _z(1 - alpha) * se
    return {
        "mean_control": float(c.mean()),
        "mean_treatment": float(t.mean()),
        "degradation": degradation,
        "se": float(se),
        "upper_bound": float(upper),
        "margin": float(margin),
        "non_inferior": bool(upper < margin),
        "alpha": alpha,
    }


def guardrail_check(
    control: np.ndarray,
    treatment: np.ndarray,
    tolerance: float,
    tolerance_type: str = "relative",
    binary: bool = False,
    higher_is_worse: bool = True,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Non-inferiority with the margin given as a tolerance (relative to control, or absolute)."""
    if tolerance_type not in ("relative", "absolute"):
        raise ValueError("tolerance_type must be 'relative' or 'absolute'")
    if not _is_finite_real(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    base = float(np.mean(control))
    margin = tolerance * abs(base) if tolerance_type == "relative" else tolerance
    out = non_inferiority(control, treatment, margin, alpha, binary, higher_is_worse)
    out.update(tolerance=tolerance, tolerance_type=tolerance_type)
    return out


def segment_effects(
    df: pd.DataFrame,
    segment: str,
    metric: str,
    alpha: float = 0.05,
    variant_col: str = "variant",
    treatment: str = "treatment",
) -> dict[str, Any]:
    """Per-level effects and a size-weighted effect over levels with estimable arms.

    Levels with fewer than two observations in either arm are excluded. The stratified weights
    cover only eligible levels; `eligible_sample_fraction` and `excluded_levels` make that scope
    visible to callers.
    """
    is_t = df[variant_col] == treatment
    levels: dict[str, Any] = {}
    excluded_levels = []
    eligible_groups = []
    for level, group in df.groupby(segment, sort=True):
        treatment_mask = group[variant_col] == treatment
        if treatment_mask.sum() < 2 or (~treatment_mask).sum() < 2:
            excluded_levels.append(str(level))
        else:
            eligible_groups.append((level, group))
    if not eligible_groups:
        raise ValueError("no segment level has at least two observations in each arm")

    aggregate = welch_ttest(df.loc[~is_t, metric], df.loc[is_t, metric], alpha)
    eligible_n = sum(len(group) for _, group in eligible_groups)
    est = var = base = 0.0
    for level, g in eligible_groups:
        gt = g[variant_col] == treatment
        r = welch_ttest(g.loc[~gt, metric], g.loc[gt, metric], alpha)
        w = len(g) / eligible_n
        est += w * r["diff"]
        var += w**2 * r["se"] ** 2
        base += w * r["mean_control"]
        levels[str(level)] = {
            "n_control": r["n_control"],
            "n_treatment": r["n_treatment"],
            "treatment_share": r["n_treatment"] / len(g),
            "weight": w,
            "mean_control": r["mean_control"],
            "diff": r["diff"],
            "relative_lift": r["relative_lift"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "p_value": r["p_value"],
        }
    se = math.sqrt(var)
    half = _z(1 - alpha / 2) * se
    shares = [v["treatment_share"] for v in levels.values()]
    sign = np.sign(aggregate["diff"])
    return {
        "segment": segment,
        "levels": levels,
        "excluded_levels": excluded_levels,
        "eligible_sample_fraction": eligible_n / len(df),
        "aggregate": {
            k: aggregate[k] for k in ("diff", "relative_lift", "ci_low", "ci_high", "p_value")
        },
        "stratified": {
            "diff": est,
            "se": se,
            "ci_low": est - half,
            "ci_high": est + half,
            "p_value": float(2 * stats.norm.sf(abs(est / se))) if se > 0 else 1.0,
            "relative_lift": est / base if base else float("nan"),
            "relative_ci_low": (est - half) / base if base else float("nan"),
            "relative_ci_high": (est + half) / base if base else float("nan"),
        },
        "max_treatment_share_gap": float(max(shares) - min(shares)) if shares else 0.0,
        "all_levels_opposite_sign_to_aggregate": bool(
            levels and all(np.sign(v["diff"]) == -sign != 0 for v in levels.values())
        ),
    }


def _user_means(codes: np.ndarray, values: np.ndarray, mask: np.ndarray, n_users: int):
    sums = np.bincount(codes[mask], weights=values[mask], minlength=n_users)
    counts = np.bincount(codes[mask], minlength=n_users)
    active = counts > 0
    return np.divide(sums, counts, out=np.zeros(n_users), where=active), active


def effect_over_time(
    daily: pd.DataFrame,
    treated: pd.Series,
    metric: str = "minutes",
    alpha: float = 0.05,
    split_day: int | None = None,
) -> dict[str, Any]:
    """Effect by calendar day, cumulative effect as of each day, and early vs late halves.

    `daily` has one row per (user_id, day); `treated` maps user_id to a boolean. Cumulative and
    half-period effects compare per-user means over the days in the window.
    """
    codes, uniques = pd.factorize(daily["user_id"])
    t_user = treated.reindex(uniques).to_numpy(dtype=bool)
    day = daily["day"].to_numpy()
    y = daily[metric].to_numpy(dtype=float)
    n = len(uniques)
    days = sorted(int(d) for d in np.unique(day))
    split = split_day if split_day is not None else days[0] + (days[-1] - days[0] + 1) // 2

    def window(mask: np.ndarray) -> dict[str, Any]:
        means, active = _user_means(codes, y, mask, n)
        r = welch_ttest(means[active & ~t_user], means[active & t_user], alpha)
        return {
            k: r[k]
            for k in ("n_control", "n_treatment", "diff", "relative_lift", "ci_low", "ci_high")
        } | {"p_value": r["p_value"]}

    by_day, cumulative = [], []
    for d in days:
        by_day.append({"day": d, **window(day == d)})
        cumulative.append({"day": d, **window(day <= d)})
    early, late = window(day < split), window(day >= split)
    return {
        "by_day": by_day,
        "cumulative": cumulative,
        "split_day": split,
        "early": early,
        "late": late,
        "late_to_early_ratio": late["diff"] / early["diff"] if early["diff"] else float("nan"),
    }
