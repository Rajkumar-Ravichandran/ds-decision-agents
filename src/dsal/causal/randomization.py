"""Design-based tests for completely randomized cluster assignments."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import chain, combinations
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

    def to_dict(self) -> dict[str, str | float | int]:
        return asdict(self)


def cluster_randomization_test(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    cluster: str,
    *,
    null_effect: float = 0.0,
    alternative: Alternative = "two-sided",
    max_assignments: int = MAX_EXACT_ASSIGNMENTS,
) -> RandomizationTestResult:
    """Test a sharp additive-effect null under complete cluster randomization.

    The test enumerates all assignments that treat the observed number of clusters.
    It imputes untreated outcomes under the sharp null ``Y(1) - Y(0) = null_effect``
    and uses a row-weighted difference in means as the test statistic. Treatment must
    be constant within each cluster. This is a design-based test for a known fixed-count
    randomization scheme; it is not a general replacement for observational inference.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas DataFrame")
    if any(not isinstance(name, str) or not name.strip() for name in (treatment, outcome, cluster)):
        raise ValueError("treatment, outcome, and cluster must be non-empty column names")
    if len({treatment, outcome, cluster}) != 3:
        raise ValueError("treatment, outcome, and cluster must name different columns")
    missing = [name for name in (treatment, outcome, cluster) if name not in df.columns]
    if missing:
        raise KeyError(f"Unknown columns: {missing}")
    if df[[treatment, outcome, cluster]].isna().any().any():
        raise ValueError("treatment, outcome, and cluster values must not be missing")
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
    n_assignments = math.comb(n_clusters, treated_clusters)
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
        assignment_indices = _assignment_indices(n_clusters, treated_clusters)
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
        ),
        method="exact fixed-count cluster randomization test of a sharp additive-effect null",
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
