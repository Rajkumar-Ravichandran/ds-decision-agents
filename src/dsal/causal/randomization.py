"""Design-based tests for completely randomized cluster assignments."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import chain, combinations, product
from typing import Literal

import numpy as np
import pandas as pd

Alternative = Literal["two-sided", "greater", "less"]
MAX_EXACT_ASSIGNMENTS = 250_000


@dataclass(frozen=True)
class RandomizationTestResult:
    """Exact randomization test of a sharp, constant additive effect."""

    statistic: float
    null_effect: float
    p_value: float
    alternative: Alternative
    assignments_enumerated: int
    treated_clusters: int
    control_clusters: int
    observations: int
    estimand: str
    assignment_mechanism: str
    method: str
    block_column: str | None = None
    blocks: int | None = None

    def to_dict(self) -> dict[str, str | float | int]:
        return asdict(self)


@dataclass(frozen=True)
class BoundedClusterATEInterval:
    """Hoeffding interval for a cluster-average effect under complete randomization."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    outcome_lower: float
    outcome_upper: float
    treated_clusters: int
    control_clusters: int
    estimand: str
    assignment_mechanism: str
    method: str

    def to_dict(self) -> dict[str, str | float | int]:
        return asdict(self)


def bounded_cluster_ate_interval(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    cluster: str,
    *,
    outcome_bounds: tuple[float, float],
    confidence_level: float = 0.95,
) -> BoundedClusterATEInterval:
    """Return a finite-sample Hoeffding interval for the cluster-average effect.

    The assignment must be complete randomization of a fixed number of clusters.
    ``outcome_bounds`` must contain every cluster's potential outcome under both
    assignments, including outcomes that are not observed. The interval uses a
    union bound for the treated and control means. It remains valid under
    heterogeneous effects, but can be wide. It does not apply to observational,
    blocked, or covariate-constrained assignment.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("df must not contain duplicate column names")
    names = (treatment, outcome, cluster)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("treatment, outcome, and cluster must be non-empty column names")
    if len(set(names)) != len(names):
        raise ValueError("treatment, outcome, and cluster must name different columns")
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise KeyError(f"Unknown columns: {missing}")
    if df[list(names)].isna().any().any():
        raise ValueError("treatment, outcome, and cluster values must not be missing")
    if not isinstance(outcome_bounds, (tuple, list)) or len(outcome_bounds) != 2:
        raise ValueError("outcome_bounds must contain a finite lower and upper bound")
    try:
        lower_bound, upper_bound = map(float, outcome_bounds)
        confidence_level = float(confidence_level)
    except (TypeError, ValueError) as exc:
        raise ValueError("bounds and confidence_level must be finite numbers") from exc
    if not np.isfinite([lower_bound, upper_bound, confidence_level]).all():
        raise ValueError("bounds and confidence_level must be finite numbers")
    if lower_bound >= upper_bound:
        raise ValueError("outcome_bounds lower value must be less than its upper value")
    if not np.isfinite(upper_bound - lower_bound):
        raise ValueError("outcome_bounds range must be finite")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    raw_treatment = df[treatment].to_numpy()
    if not np.isin(raw_treatment, (0, 1, False, True)).all():
        raise ValueError("treatment must contain only 0 and 1")
    values = pd.to_numeric(df[outcome], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("outcome must contain only finite numeric values")

    cluster_data = pd.DataFrame(
        {"treatment": raw_treatment.astype(np.int8), "outcome": values, "cluster": df[cluster]}
    )
    grouped = cluster_data.groupby("cluster", sort=False, observed=True)
    if grouped["treatment"].nunique().gt(1).any():
        raise ValueError("treatment must be constant within each cluster")
    cluster_means = grouped["outcome"].mean()
    cluster_treatment = grouped["treatment"].first()
    observed = cluster_means.to_numpy(dtype=float)
    if ((observed < lower_bound) | (observed > upper_bound)).any():
        raise ValueError("observed cluster means must be within outcome_bounds")
    treated_means = cluster_means[cluster_treatment == 1]
    control_means = cluster_means[cluster_treatment == 0]
    n_treated = len(treated_means)
    n_control = len(control_means)
    if n_treated == 0 or n_control == 0:
        raise ValueError("at least one treated and one control cluster are required")

    estimate = float(treated_means.mean() - control_means.mean())
    width = upper_bound - lower_bound
    log_term = math.log(4.0 / (1.0 - confidence_level))
    radius = (
        width
        * math.sqrt(log_term / 2.0)
        * (1.0 / math.sqrt(n_treated) + 1.0 / math.sqrt(n_control))
    )
    if not np.isfinite([estimate, radius]).all():
        raise ValueError("interval calculation must be finite")
    effect_lower = lower_bound - upper_bound
    effect_upper = upper_bound - lower_bound
    return BoundedClusterATEInterval(
        estimate=estimate,
        lower=max(effect_lower, estimate - radius),
        upper=min(effect_upper, estimate + radius),
        confidence_level=confidence_level,
        outcome_lower=lower_bound,
        outcome_upper=upper_bound,
        treated_clusters=n_treated,
        control_clusters=n_control,
        estimand="finite-population cluster-average treatment effect",
        assignment_mechanism="complete randomization with a fixed treated-cluster count",
        method="two-sided Hoeffding bounds for arm means with a union bound",
    )


def cluster_randomization_test(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    cluster: str,
    *,
    null_effect: float = 0.0,
    alternative: Alternative = "two-sided",
    max_assignments: int = MAX_EXACT_ASSIGNMENTS,
    block: str | None = None,
) -> RandomizationTestResult:
    """Test a sharp additive-effect null under complete or blocked randomization.

    Without ``block``, the test enumerates all assignments that treat the observed
    number of clusters. With ``block``, it preserves each block's observed treated
    cluster count. It imputes untreated outcomes under the sharp null
    ``Y(1) - Y(0) = null_effect`` and uses a row-weighted difference in means as the
    test statistic. Treatment and block membership must be constant within clusters.
    This is a design-based test for a known fixed-count randomization scheme; it does
    not support covariate-constrained rerandomization or observational inference.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("df must not contain duplicate column names")
    names = (treatment, outcome, cluster) + ((block,) if block is not None else ())
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("treatment, outcome, and cluster must be non-empty column names")
    if len(set(names)) != len(names):
        raise ValueError("treatment, outcome, cluster, and block must name different columns")
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise KeyError(f"Unknown columns: {missing}")
    if df[list(names)].isna().any().any():
        raise ValueError("treatment, outcome, cluster, and block values must not be missing")
    if isinstance(null_effect, (bool, np.bool_)):
        raise ValueError("null_effect must be finite")
    try:
        null_effect = float(null_effect)
    except (TypeError, ValueError) as exc:
        raise ValueError("null_effect must be finite") from exc
    if isinstance(null_effect, (bool, np.bool_)) or not np.isfinite(null_effect):
        raise ValueError("null_effect must be finite")
    if not isinstance(alternative, str) or alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")
    if (
        isinstance(max_assignments, bool)
        or not isinstance(max_assignments, int)
        or max_assignments < 1
    ):
        raise ValueError("max_assignments must be a positive integer")
    if max_assignments > MAX_EXACT_ASSIGNMENTS:
        raise ValueError(
            f"max_assignments must not exceed the safety cap of {MAX_EXACT_ASSIGNMENTS}"
        )

    raw_treatment = df[treatment].to_numpy()
    if not np.isin(raw_treatment, (0, 1, False, True)).all():
        raise ValueError("treatment must contain only 0 and 1")
    assignment = raw_treatment.astype(np.int8)
    observed_outcome = pd.to_numeric(df[outcome], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(observed_outcome).all():
        raise ValueError("outcome must contain only finite numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        adjusted_outcome = observed_outcome - null_effect * assignment
    if not np.isfinite(adjusted_outcome).all():
        raise ValueError("outcomes adjusted under the sharp null must be finite")

    cluster_codes, cluster_labels = pd.factorize(df[cluster], sort=False)
    n_clusters = len(cluster_labels)
    cluster_block_codes: np.ndarray | None = None
    if block is not None:
        row_block_codes, block_labels = pd.factorize(df[block], sort=False)
        cluster_block_codes = np.full(n_clusters, -1, dtype=np.int64)
        for cluster_code, block_code in zip(cluster_codes, row_block_codes, strict=True):
            prior = cluster_block_codes[cluster_code]
            if prior not in (-1, block_code):
                raise ValueError("each cluster must belong to exactly one block")
            cluster_block_codes[cluster_code] = block_code
        if np.any(cluster_block_codes < 0):
            raise ValueError("each cluster must belong to exactly one block")
    else:
        block_labels = None
    treatment_by_cluster = np.empty(n_clusters, dtype=np.int8)
    outcome_sum_by_cluster = np.bincount(
        cluster_codes,
        weights=adjusted_outcome,
        minlength=n_clusters,
    )
    if not np.isfinite(outcome_sum_by_cluster).all():
        raise ValueError("cluster outcome sums must be finite")
    size_by_cluster = np.bincount(cluster_codes, minlength=n_clusters)
    treated_rows_by_cluster = np.bincount(
        cluster_codes,
        weights=assignment,
        minlength=n_clusters,
    )
    if np.any((treated_rows_by_cluster != 0) & (treated_rows_by_cluster != size_by_cluster)):
        raise ValueError("treatment must be constant within each cluster")
    treatment_by_cluster[:] = (treated_rows_by_cluster > 0).astype(np.int8)

    treated_clusters = int(treatment_by_cluster.sum())
    control_clusters = n_clusters - treated_clusters
    if treated_clusters < 1 or control_clusters < 1:
        raise ValueError("at least one treated and one control cluster are required")
    if cluster_block_codes is None:
        blocks = [(np.arange(n_clusters), treated_clusters)]
    else:
        blocks = [
            (
                np.flatnonzero(cluster_block_codes == block_code),
                int(treatment_by_cluster[cluster_block_codes == block_code].sum()),
            )
            for block_code in range(len(block_labels))
        ]
    n_assignments = math.prod(
        math.comb(len(indices), block_treated_count) for indices, block_treated_count in blocks
    )
    if n_assignments > max_assignments:
        raise ValueError(
            f"exact test needs {n_assignments} assignments, above max_assignments="
            f"{max_assignments}; exact enumeration is not available for this allocation space"
        )

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        observed = _difference_in_means(
            outcome_sum_by_cluster,
            size_by_cluster,
            np.flatnonzero(treatment_by_cluster),
        )
        if cluster_block_codes is None:
            assignment_indices = _assignment_indices(n_clusters, treated_clusters)
        else:
            assignment_indices = np.empty((n_assignments, treated_clusters), dtype=np.int32)
            assignment_options = [
                combinations(indices.tolist(), block_treated_count)
                for indices, block_treated_count in blocks
            ]
            for row_index, selected_by_block in enumerate(product(*assignment_options)):
                assignment_indices[row_index] = tuple(chain.from_iterable(selected_by_block))
        permuted = _differences_in_means(
            outcome_sum_by_cluster,
            size_by_cluster,
            assignment_indices,
        )
    if not np.isfinite(observed) or not np.isfinite(permuted).all():
        raise ValueError("randomization test statistics must be finite")
    tolerance = 1e-12 * max(1.0, abs(observed))
    if alternative == "two-sided":
        extreme = np.abs(permuted) >= abs(observed) - tolerance
    elif alternative == "greater":
        extreme = permuted >= observed - tolerance
    else:
        extreme = permuted <= observed + tolerance

    return RandomizationTestResult(
        statistic=float(observed),
        null_effect=null_effect,
        p_value=float(np.count_nonzero(extreme) / n_assignments),
        alternative=alternative,
        assignments_enumerated=n_assignments,
        treated_clusters=treated_clusters,
        control_clusters=control_clusters,
        observations=len(df),
        estimand="row-weighted difference in means",
        assignment_mechanism=(
            "complete randomization across all allocations with the observed treated-cluster count"
            if cluster_block_codes is None
            else "blocked complete randomization with fixed treated-cluster counts per block"
        ),
        method="exact fixed-count cluster randomization test of a sharp additive-effect null",
        block_column=block,
        blocks=None if cluster_block_codes is None else len(blocks),
    )


def bernoulli_cluster_randomization_test(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    cluster: str,
    assignment_probability: str,
    *,
    null_effect: float = 0.0,
    alternative: Alternative = "two-sided",
    max_assignments: int = MAX_EXACT_ASSIGNMENTS,
) -> RandomizationTestResult:
    """Test a sharp constant-effect null under independent cluster Bernoulli assignment.

    Each cluster is assigned independently with the known probability in
    ``assignment_probability``. The test enumerates all ``2 ** clusters``
    allocations and weights each allocation by its design probability. Its
    statistic is the cluster-size-weighted Horvitz-Thompson contrast, so it is
    defined even for allocations with no treated or no control clusters. The
    p-value compares ``statistic - null_effect`` across assignments; the returned
    ``statistic`` is the observed estimate minus the candidate effect.

    This test is exact for the specified independent assignment design and the
    sharp null that every cluster has the same additive effect. It does not test
    a heterogeneous average-effect null. Probabilities must be known design
    probabilities, not estimates from outcomes. Blocked or dependent assignment
    designs are not supported. Enumeration stops at ``max_assignments``.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("df must not contain duplicate column names")
    names = (treatment, outcome, cluster, assignment_probability)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(
            "treatment, outcome, cluster, and probability must be non-empty column names"
        )
    if len(set(names)) != len(names):
        raise ValueError("treatment, outcome, cluster, and probability must name different columns")
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise KeyError(f"Unknown columns: {missing}")
    if df[list(names)].isna().any().any():
        raise ValueError("treatment, outcome, cluster, and probability values must not be missing")
    if isinstance(null_effect, (bool, np.bool_)):
        raise ValueError("null_effect must be finite")
    try:
        null_effect = float(null_effect)
    except (TypeError, ValueError) as exc:
        raise ValueError("null_effect must be finite") from exc
    if not np.isfinite(null_effect):
        raise ValueError("null_effect must be finite")
    if not isinstance(alternative, str) or alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")
    if (
        isinstance(max_assignments, bool)
        or not isinstance(max_assignments, int)
        or max_assignments < 1
    ):
        raise ValueError("max_assignments must be a positive integer")
    if max_assignments > MAX_EXACT_ASSIGNMENTS:
        raise ValueError(
            f"max_assignments must not exceed the safety cap of {MAX_EXACT_ASSIGNMENTS}"
        )

    raw_treatment = df[treatment].to_numpy()
    if not np.isin(raw_treatment, (0, 1, False, True)).all():
        raise ValueError("treatment must contain only 0 and 1")
    try:
        outcome_values = pd.to_numeric(df[outcome], errors="raise").to_numpy(dtype=float)
        probability_values = pd.to_numeric(df[assignment_probability], errors="raise").to_numpy(
            dtype=float
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("outcome and assignment probabilities must be numeric") from exc
    if not np.isfinite(outcome_values).all():
        raise ValueError("outcome must contain only finite numeric values")
    if not np.isfinite(probability_values).all() or np.any(
        (probability_values <= 0) | (probability_values >= 1)
    ):
        raise ValueError("assignment probabilities must be finite and strictly between 0 and 1")

    try:
        cluster_codes, cluster_labels = pd.factorize(df[cluster], sort=False)
    except TypeError as exc:
        raise ValueError("cluster values must be hashable") from exc
    n_clusters = len(cluster_labels)
    if n_clusters < 2:
        raise ValueError("at least two clusters are required")
    n_assignments = 1 << n_clusters
    if n_assignments > max_assignments:
        raise ValueError(
            f"exact test needs {n_assignments} assignments, above max_assignments="
            f"{max_assignments}; exact enumeration is not available for this design"
        )

    treatment_values = raw_treatment.astype(np.int8)
    cluster_sizes = np.bincount(cluster_codes, minlength=n_clusters).astype(float)
    treatment_sums = np.bincount(cluster_codes, weights=treatment_values, minlength=n_clusters)
    if np.any((treatment_sums != 0) & (treatment_sums != cluster_sizes)):
        raise ValueError("treatment must be constant within each cluster")
    treatment_by_cluster = (treatment_sums > 0).astype(np.int8)

    probability_min = np.full(n_clusters, np.inf)
    probability_max = np.full(n_clusters, -np.inf)
    np.minimum.at(probability_min, cluster_codes, probability_values)
    np.maximum.at(probability_max, cluster_codes, probability_values)
    if not np.array_equal(probability_min, probability_max):
        raise ValueError("assignment probability must be constant within each cluster")

    adjusted_outcome = outcome_values - null_effect * treatment_values
    if not np.isfinite(adjusted_outcome).all():
        raise ValueError("outcomes adjusted under the sharp null must be finite")
    outcome_sums = np.bincount(cluster_codes, weights=adjusted_outcome, minlength=n_clusters)
    outcome_means_under_null = outcome_sums / cluster_sizes

    codes = np.arange(n_assignments, dtype=np.uint64)
    bit_positions = np.arange(n_clusters, dtype=np.uint64)
    assignments = ((codes[:, None] >> bit_positions) & 1).astype(float)
    probability = probability_min
    log_assignment_probability = assignments @ np.log(probability) + (1.0 - assignments) @ np.log1p(
        -probability
    )
    max_log_probability = float(log_assignment_probability.max())
    design_weights = np.exp(log_assignment_probability - max_log_probability)
    design_weights /= design_weights.sum()

    total_weight = float(cluster_sizes.sum())
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        treated_mean = (
            (assignments * (outcome_means_under_null + null_effect) / probability)
            @ cluster_sizes
            / total_weight
        )
        control_mean = (
            ((1.0 - assignments) * outcome_means_under_null / (1.0 - probability))
            @ cluster_sizes
            / total_weight
        )
        statistics = treated_mean - control_mean
    if not np.isfinite(statistics).all():
        raise ValueError("randomization test statistics must be finite")

    with np.errstate(over="ignore", invalid="ignore"):
        centered_statistics = statistics - null_effect
    if not np.isfinite(centered_statistics).all():
        raise ValueError("null-centered randomization statistics must be finite")

    observed_code = sum(int(value) << index for index, value in enumerate(treatment_by_cluster))
    observed_statistic = float(centered_statistics[observed_code])
    tolerance = 1e-12 * max(1.0, abs(observed_statistic))
    if alternative == "two-sided":
        extreme = np.abs(centered_statistics) >= abs(observed_statistic) - tolerance
    elif alternative == "greater":
        extreme = centered_statistics >= observed_statistic - tolerance
    else:
        extreme = centered_statistics <= observed_statistic + tolerance
    p_value = float(np.clip(design_weights[extreme].sum(), 0.0, 1.0))

    treated_clusters = int(treatment_by_cluster.sum())
    return RandomizationTestResult(
        statistic=observed_statistic,
        null_effect=null_effect,
        p_value=p_value,
        alternative=alternative,
        assignments_enumerated=n_assignments,
        treated_clusters=treated_clusters,
        control_clusters=n_clusters - treated_clusters,
        observations=len(df),
        estimand="individual-average treatment effect",
        assignment_mechanism="independent cluster Bernoulli assignment with known probabilities",
        method="exact probability-weighted cluster Horvitz-Thompson test of a sharp additive-effect null",
    )


def did_randomization_test(
    df: pd.DataFrame,
    unit: str,
    time: str,
    treatment: str,
    outcome: str,
    pre_period: object,
    post_period: object,
    *,
    null_effect: float = 0.0,
    alternative: Alternative = "two-sided",
    max_assignments: int = MAX_EXACT_ASSIGNMENTS,
    block: str | None = None,
) -> RandomizationTestResult:
    """Run an exact DiD randomization test for a sharp additive effect.

    This method accepts a balanced two-period panel with one row per unit and period.
    Treatment must be zero before intervention and constant by unit afterward. It tests
    the sharp null that every treated unit has the same additive effect, under complete
    or blocked fixed-count random assignment of units. It does not support observational
    DiD, staggered treatment, unbalanced panels, or heterogeneous-effect nulls.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("df must not contain duplicate column names")
    names = (unit, time, treatment, outcome) + ((block,) if block is not None else ())
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("unit, time, treatment, and outcome must be non-empty column names")
    if len(set(names)) != len(names):
        raise ValueError("unit, time, treatment, outcome, and block must name different columns")
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise KeyError(f"Unknown columns: {missing}")
    if df[list(names)].isna().any().any():
        raise ValueError("unit, time, treatment, outcome, and block values must not be missing")
    if pre_period == post_period:
        raise ValueError("pre_period and post_period must be different")
    if set(df[time].unique()) != {pre_period, post_period}:
        raise ValueError("time must contain exactly the specified pre- and post-period values")
    if df.duplicated([unit, time]).any():
        raise ValueError("each unit must have exactly one row in each period")
    if df.groupby(unit, sort=False)[time].nunique().ne(2).any():
        raise ValueError("the panel must be balanced with both periods for each unit")
    if block is not None and df.groupby(unit, sort=False)[block].nunique().ne(1).any():
        raise ValueError("each unit must belong to one block across both periods")

    raw_treatment = df[treatment].to_numpy()
    if not np.isin(raw_treatment, (0, 1, False, True)).all():
        raise ValueError("treatment must contain only 0 and 1")
    pre = df.loc[df[time] == pre_period]
    post = df.loc[df[time] == post_period]
    if not np.all(pre[treatment].to_numpy() == 0):
        raise ValueError("treatment must be zero in the pre-period")

    pre = pre.set_index(unit)
    post = post.set_index(unit).reindex(pre.index)
    if post[treatment].isna().any():
        raise ValueError("the panel must contain both periods for every unit")
    pre_outcome = pd.to_numeric(pre[outcome], errors="raise").to_numpy(dtype=float)
    post_outcome = pd.to_numeric(post[outcome], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(pre_outcome).all() or not np.isfinite(post_outcome).all():
        raise ValueError("outcome must contain only finite numeric values")
    difference = post_outcome - pre_outcome
    if not np.isfinite(difference).all():
        raise ValueError("unit-level outcome changes must be finite")

    reduced = pd.DataFrame(
        {
            unit: pre.index.to_numpy(),
            treatment: post[treatment].to_numpy(dtype=np.int8),
            outcome: difference,
        }
    )
    if block is not None:
        block_by_unit = pre[block]
        reduced[block] = block_by_unit.to_numpy()
    return cluster_randomization_test(
        reduced,
        treatment=treatment,
        outcome=outcome,
        cluster=unit,
        null_effect=null_effect,
        alternative=alternative,
        max_assignments=max_assignments,
        block=block,
    )


def _difference_in_means(
    outcome_sums: np.ndarray,
    cluster_sizes: np.ndarray,
    treated_cluster_ids: np.ndarray,
) -> float:
    treated_sum = float(outcome_sums[treated_cluster_ids].sum())
    treated_n = int(cluster_sizes[treated_cluster_ids].sum())
    control_sum = float(outcome_sums.sum() - treated_sum)
    control_n = int(cluster_sizes.sum() - treated_n)
    return treated_sum / treated_n - control_sum / control_n


def _differences_in_means(
    outcome_sums: np.ndarray,
    cluster_sizes: np.ndarray,
    assignments: np.ndarray,
) -> np.ndarray:
    treated_sums = outcome_sums[assignments].sum(axis=1)
    treated_sizes = cluster_sizes[assignments].sum(axis=1)
    control_sums = outcome_sums.sum() - treated_sums
    control_sizes = cluster_sizes.sum() - treated_sizes
    return treated_sums / treated_sizes - control_sums / control_sizes


@lru_cache(maxsize=4)
def _assignment_indices(n_clusters: int, treated_clusters: int) -> np.ndarray:
    count = math.comb(n_clusters, treated_clusters)
    indices = np.fromiter(
        chain.from_iterable(combinations(range(n_clusters), treated_clusters)),
        dtype=np.int32,
        count=count * treated_clusters,
    ).reshape(count, treated_clusters)
    indices.flags.writeable = False
    return indices
