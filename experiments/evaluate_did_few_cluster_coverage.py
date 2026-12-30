"""Compare few-cluster intervals for two-way fixed-effects DiD."""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dsal.causal.estimators import did
from dsal.causal.randomization import did_randomization_test

MAX_RANDOMIZATION_ASSIGNMENTS = 10_000


def _wilson(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    if trials < 1:
        raise ValueError("trials must be positive")
    z = float(stats.norm.ppf(1 - alpha / 2))
    proportion = successes / trials
    denominator = 1 + z**2 / trials
    center = (proportion + z**2 / (2 * trials)) / denominator
    margin = (
        z * np.sqrt(proportion * (1 - proportion) / trials + z**2 / (4 * trials**2)) / denominator
    )
    return float(center - margin), float(center + margin)


def _simulate_panel(
    rng: np.random.Generator,
    *,
    clusters: int,
    treated_clusters: int,
    effect: float,
    cluster_trend_sd: float,
    individual_noise_sd: float,
) -> pd.DataFrame:
    """Create a randomized four-period panel with unit-specific trend shocks."""
    treated = np.zeros(clusters, dtype=int)
    treated[rng.choice(clusters, size=treated_clusters, replace=False)] = 1
    period = np.tile(np.arange(4), clusters)
    unit = np.repeat(np.arange(clusters), 4)
    group = np.repeat(treated, 4)
    unit_effect = np.repeat(rng.normal(0, 4, size=clusters), 4)
    random_trend = np.repeat(rng.normal(0, cluster_trend_sd, size=clusters), 4)
    time_effect = np.tile(np.array([0.0, 0.4, 0.9, 1.3]), clusters)
    post = (period >= 2).astype(int)
    outcome = (
        unit_effect
        + time_effect
        + random_trend * period
        + effect * group * post
        + rng.normal(0, individual_noise_sd, size=len(unit))
    )
    return pd.DataFrame(
        {
            "unit": unit,
            "period": period,
            "treatment": group * post,
            "outcome": outcome,
        }
    )


def _collapse_pre_post(panel: pd.DataFrame) -> pd.DataFrame:
    """Reduce a balanced panel to each unit's mean post-minus-pre change."""
    pre = panel.loc[panel["period"] < 2].groupby("unit", sort=False)["outcome"].mean()
    post_rows = panel.loc[panel["period"] >= 2]
    post = post_rows.groupby("unit", sort=False)["outcome"].mean()
    assignment = post_rows.groupby("unit", sort=False)["treatment"].max()
    rows = []
    for unit in pre.index:
        rows.extend(
            [
                {"unit": unit, "period": 0, "treatment": 0, "outcome": pre.loc[unit]},
                {
                    "unit": unit,
                    "period": 1,
                    "treatment": int(assignment.loc[unit]),
                    "outcome": post.loc[unit],
                },
            ]
        )
    return pd.DataFrame(rows)


def _cluster_jackknife_se(panel: pd.DataFrame) -> float:
    """Return delete-one-cluster jackknife SE for balanced two-group DiD."""
    pre_rows = panel.loc[panel["period"] < 2]
    post_rows = panel.loc[panel["period"] >= 2]
    pre = pre_rows.groupby("unit", sort=True)["outcome"].mean()
    post = post_rows.groupby("unit", sort=True)["outcome"].mean()
    assignment = post_rows.groupby("unit", sort=True)["treatment"].max()
    if not pre.index.equals(post.index) or not pre.index.equals(assignment.index):
        raise ValueError("jackknife requires a balanced panel and fixed cluster assignment")
    pre_counts = pre_rows.groupby("unit", sort=True).size()
    post_counts = post_rows.groupby("unit", sort=True).size()
    if not pre_counts.eq(2).all() or not post_counts.eq(2).all():
        raise ValueError("jackknife requires two pre-treatment and two post-treatment rows per cluster")
    assignment_min = post_rows.groupby("unit", sort=True)["treatment"].min()
    if not assignment_min.equals(assignment):
        raise ValueError("jackknife requires fixed assignment within each cluster")
    if not assignment.isin([0, 1]).all():
        raise ValueError("jackknife requires binary cluster assignment")
    treated = assignment.to_numpy(dtype=bool)
    changes = (post - pre).to_numpy(dtype=float)
    if treated.sum() < 2 or (~treated).sum() < 2:
        raise ValueError("jackknife requires at least two treated and two control clusters")

    treated_sum = float(changes[treated].sum())
    control_sum = float(changes[~treated].sum())
    treated_count = int(treated.sum())
    control_count = int((~treated).sum())
    leave_one_out = np.empty(len(changes), dtype=float)
    for index, (change, is_treated) in enumerate(zip(changes, treated, strict=True)):
        if is_treated:
            leave_one_out[index] = (
                (treated_sum - change) / (treated_count - 1) - control_sum / control_count
            )
        else:
            leave_one_out[index] = (
                treated_sum / treated_count
                - (control_sum - change) / (control_count - 1)
            )
    centered = leave_one_out - leave_one_out.mean()
    return float(np.sqrt((len(changes) - 1) / len(changes) * np.dot(centered, centered)))


def _summarize(
    covered: list[bool], widths: list[float], estimation_errors: list[float]
) -> dict[str, Any]:
    successes = sum(covered)
    trials = len(covered)
    low, high = _wilson(successes, trials)
    return {
        "successful_replicates": trials,
        "covered_replicates": successes,
        "coverage": successes / trials,
        "wilson_95": [low, high],
        "mean_estimation_error": float(np.mean(estimation_errors)),
        "mean_interval_width": float(np.mean(widths)),
    }


def _randomization_summary(assignment_count: int, p_values: list[float]) -> dict[str, Any]:
    if not p_values:
        return {
            "assignment_count": assignment_count,
            "tested_replicates": 0,
            "status": (
                "not run because exact enumeration exceeds "
                f"{MAX_RANDOMIZATION_ASSIGNMENTS} assignments"
            ),
        }
    accepted = sum(value > 0.05 for value in p_values)
    return {
        "assignment_count": assignment_count,
        "tested_replicates": len(p_values),
        "accepted_true_effect": accepted,
        "nonrejection_rate_at_true_effect": accepted / len(p_values),
        "wilson_95": list(_wilson(accepted, len(p_values))),
        "mean_p_value": float(np.mean(p_values)),
        "null": "sharp constant additive effect equal to the simulated true effect",
    }


def _fixed_count_assignment_matrix(clusters: int, treated_clusters: int) -> np.ndarray:
    assignments = np.zeros((math.comb(clusters, treated_clusters), clusters), dtype=np.int8)
    for row, treated in enumerate(combinations(range(clusters), treated_clusters)):
        assignments[row, list(treated)] = 1
    return assignments


def _exact_ri_confidence_hull(
    changes: np.ndarray,
    observed_treatment: np.ndarray,
    assignments: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Invert the exact two-sided difference-in-means test for a constant effect.

    The result is the convex hull of every accepted parameter value. The exact
    acceptance set can have multiple components, so callers must keep the component
    count and treat the hull as conservative when it exceeds one.
    """
    changes = np.asarray(changes, dtype=float)
    raw_treatment = np.asarray(observed_treatment)
    raw_assignments = np.asarray(assignments)
    if changes.ndim != 1 or len(changes) < 2 or not np.isfinite(changes).all():
        raise ValueError("changes must be a finite one-dimensional array with at least two values")
    if raw_treatment.shape != changes.shape or not np.isin(raw_treatment, (0, 1)).all():
        raise ValueError("observed_treatment must be a binary vector matching changes")
    if not np.isin(raw_assignments, (0, 1)).all():
        raise ValueError("assignments must contain only binary allocations")
    observed_treatment = raw_treatment.astype(np.int8)
    assignments = raw_assignments.astype(np.int8)
    treated_clusters = int(observed_treatment.sum())
    clusters = len(changes)
    if not 1 <= treated_clusters < clusters:
        raise ValueError("observed_treatment must include treated and control clusters")
    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("alpha must be finite and between zero and one") from exc
    if isinstance(alpha, bool) or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and between zero and one")
    expected = math.comb(clusters, treated_clusters)
    if (
        assignments.ndim != 2
        or assignments.shape != (expected, clusters)
        or not np.isin(assignments, (0, 1)).all()
        or not np.all(assignments.sum(axis=1) == treated_clusters)
    ):
        raise ValueError("assignments must enumerate every fixed-count cluster allocation")
    if not np.any(np.all(assignments == observed_treatment, axis=1)):
        raise ValueError("assignments must include the observed treatment allocation")

    # Randomization contrasts are unchanged by a common outcome shift. Remove that
    # shift before summation so large baselines do not erase small cluster differences.
    changes = changes - changes[0]

    assignment_count = len(assignments)
    required_extreme = math.ceil(alpha * assignment_count)
    assigned_outcomes = assignments @ changes
    assigned_treatment = assignments @ observed_treatment
    permuted_intercepts = (
        assigned_outcomes / treated_clusters
        - (changes.sum() - assigned_outcomes) / (clusters - treated_clusters)
    )
    permuted_slopes = (
        assigned_treatment / treated_clusters
        - (treated_clusters - assigned_treatment) / (clusters - treated_clusters)
    )
    observed_estimate = float(
        changes[observed_treatment == 1].mean() - changes[observed_treatment == 0].mean()
    )

    events: list[tuple[float, int, int]] = []
    baseline_extreme = 0

    def add_interval(lower: float, upper: float) -> None:
        nonlocal baseline_extreme
        if lower == -math.inf:
            baseline_extreme += 1
        else:
            events.append((lower, 1, 0))
        if upper != math.inf:
            events.append((upper, 0, 1))

    for intercept, slope in zip(permuted_intercepts, permuted_slopes, strict=True):
        # |intercept - slope * effect| >= |observed_estimate - effect|.
        quadratic = float(slope * slope - 1)
        linear = float(2 * (observed_estimate - intercept * slope))
        constant = float((intercept - observed_estimate) * (intercept + observed_estimate))
        if quadratic == 0.0:
            if linear == 0.0:
                if constant >= 0.0:
                    add_interval(-math.inf, math.inf)
                continue
            root = -constant / linear
            if linear > 0:
                add_interval(root, math.inf)
            else:
                add_interval(-math.inf, root)
            continue

        discriminant = linear * linear - 4 * quadratic * constant
        disc_tolerance = 1e-12 * max(1.0, linear * linear, abs(4 * quadratic * constant))
        if discriminant < -disc_tolerance:
            if quadratic > 0:
                add_interval(-math.inf, math.inf)
            continue
        if abs(discriminant) <= disc_tolerance:
            root = -linear / (2 * quadratic)
            if quadratic < 0:
                add_interval(root, root)
            else:
                add_interval(-math.inf, math.inf)
            continue

        root_delta = math.sqrt(discriminant)
        roots = sorted(
            (
                (-linear - root_delta) / (2 * quadratic),
                (-linear + root_delta) / (2 * quadratic),
            )
        )
        if quadratic < 0:
            add_interval(roots[0], roots[1])
        else:
            add_interval(-math.inf, roots[0])
            add_interval(roots[1], math.inf)

    events.sort(key=lambda event: event[0])
    confidence_lower: float | None = None
    confidence_upper: float | None = None
    components = int(baseline_extreme >= required_extreme)
    if baseline_extreme >= required_extreme:
        confidence_lower = -math.inf
    active_left = baseline_extreme >= required_extreme
    current_depth = baseline_extreme
    index = 0
    while index < len(events):
        point = events[index][0]
        entering = 0
        exiting = 0
        while index < len(events) and events[index][0] == point:
            entering += events[index][1]
            exiting += events[index][2]
            index += 1
        point_depth = current_depth + entering
        point_accepted = point_depth >= required_extreme
        if point_accepted:
            if not active_left:
                components += 1
            confidence_lower = point if confidence_lower is None else min(confidence_lower, point)
            confidence_upper = point if confidence_upper is None else max(confidence_upper, point)
        current_depth = point_depth - exiting
        active_left = current_depth >= required_extreme
    if current_depth >= required_extreme:
        confidence_upper = math.inf
    if confidence_lower is None or confidence_upper is None:
        raise ValueError("exact randomization inversion produced an empty confidence set")
    return {
        "lower": float(confidence_lower),
        "upper": float(confidence_upper),
        "accepted_components": components,
        "assignments_enumerated": assignment_count,
    }


def _randomization_ci_summary(
    assignment_count: int,
    covered: list[bool],
    widths: list[float],
    components: list[int],
) -> dict[str, Any]:
    if not covered:
        return {
            "assignment_count": assignment_count,
            "tested_replicates": 0,
            "status": (
                "not run because exact enumeration exceeds "
                f"{MAX_RANDOMIZATION_ASSIGNMENTS} assignments"
            ),
        }
    successes = sum(covered)
    low, high = _wilson(successes, len(covered))
    return {
        "assignment_count": assignment_count,
        "tested_replicates": len(covered),
        "covered_replicates": successes,
        "coverage": successes / len(covered),
        "wilson_95": [low, high],
        "mean_hull_width": float(np.mean(widths)),
        "mean_accepted_components": float(np.mean(components)),
        "null": "sharp constant additive effect under the simulated fixed-count assignment",
        "interval": "convex hull of the exact two-sided randomization-test acceptance set",
    }


def run_grid(
    *,
    replicates: int = 1000,
    cluster_counts: tuple[int, ...] = (20, 40),
    effect: float = 2.0,
    cluster_trend_sd: float = 2.0,
    individual_noise_sd: float = 1.0,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Measure interval coverage and size under fixed-count cluster assignment."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if not isinstance(cluster_counts, tuple) or not cluster_counts:
        raise ValueError("cluster_counts must be a non-empty tuple")
    if any(
        isinstance(count, bool) or not isinstance(count, int) or count < 8
        for count in cluster_counts
    ):
        raise ValueError("each cluster count must be an integer of at least 8")
    if len(set(cluster_counts)) != len(cluster_counts):
        raise ValueError("cluster_counts must not contain duplicates")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    numeric_values: dict[str, float] = {}
    for name, value in (
        ("effect", effect),
        ("cluster_trend_sd", cluster_trend_sd),
        ("individual_noise_sd", individual_noise_sd),
    ):
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite") from exc
        if isinstance(value, bool) or not np.isfinite(numeric):
            raise ValueError(f"{name} must be finite")
        numeric_values[name] = numeric
    effect = numeric_values["effect"]
    cluster_trend_sd = numeric_values["cluster_trend_sd"]
    individual_noise_sd = numeric_values["individual_noise_sd"]
    if cluster_trend_sd < 0 or individual_noise_sd < 0:
        raise ValueError("noise standard deviations must be non-negative")

    scenarios: list[dict[str, Any]] = []
    for scenario_index, clusters in enumerate(cluster_counts):
        treated_counts = tuple(sorted({2, max(2, clusters // 5), clusters // 2}))
        for treated_clusters in treated_counts:
            if treated_clusters >= clusters - 1:
                continue
            covered = {
                "normal_1.96": [],
                "t_clusters_minus_1": [],
                "jackknife_t_clusters_minus_1": [],
            }
            widths = {name: [] for name in covered}
            estimation_errors = {name: [] for name in covered}
            randomization_p_values: list[float] = []
            assignment_count = math.comb(clusters, treated_clusters)
            assignment_matrix = (
                _fixed_count_assignment_matrix(clusters, treated_clusters)
                if assignment_count <= MAX_RANDOMIZATION_ASSIGNMENTS
                else None
            )
            randomization_ci_covered: list[bool] = []
            randomization_ci_widths: list[float] = []
            randomization_ci_components: list[int] = []
            for replicate in range(replicates):
                rng = np.random.default_rng([seed, scenario_index, treated_clusters, replicate])
                panel = _simulate_panel(
                    rng,
                    clusters=clusters,
                    treated_clusters=treated_clusters,
                    effect=effect,
                    cluster_trend_sd=cluster_trend_sd,
                    individual_noise_sd=individual_noise_sd,
                )
                estimate = did(panel, "unit", "period", "treatment", "outcome")
                normal_width = 2 * float(stats.norm.ppf(0.975)) * estimate.se
                t_width = 2 * float(stats.t.ppf(0.975, df=clusters - 1)) * estimate.se
                jackknife_se = _cluster_jackknife_se(panel)
                jackknife_width = (
                    2 * float(stats.t.ppf(0.975, df=clusters - 1)) * jackknife_se
                )
                covered["normal_1.96"].append(
                    estimate.estimate - normal_width / 2
                    <= effect
                    <= estimate.estimate + normal_width / 2
                )
                covered["t_clusters_minus_1"].append(
                    estimate.estimate - t_width / 2 <= effect <= estimate.estimate + t_width / 2
                )
                covered["jackknife_t_clusters_minus_1"].append(
                    estimate.estimate - jackknife_width / 2
                    <= effect
                    <= estimate.estimate + jackknife_width / 2
                )
                widths["normal_1.96"].append(normal_width)
                widths["t_clusters_minus_1"].append(t_width)
                widths["jackknife_t_clusters_minus_1"].append(jackknife_width)
                for method in covered:
                    estimation_errors[method].append(estimate.estimate - effect)
                if assignment_count <= MAX_RANDOMIZATION_ASSIGNMENTS:
                    randomization_result = did_randomization_test(
                        _collapse_pre_post(panel),
                        "unit",
                        "period",
                        "treatment",
                        "outcome",
                        pre_period=0,
                        post_period=1,
                        null_effect=effect,
                        max_assignments=MAX_RANDOMIZATION_ASSIGNMENTS,
                    )
                    randomization_p_values.append(randomization_result.p_value)
                    pre = panel.loc[panel["period"] < 2].groupby("unit", sort=True)["outcome"].mean()
                    post_rows = panel.loc[panel["period"] >= 2]
                    post = post_rows.groupby("unit", sort=True)["outcome"].mean()
                    observed_treatment = (
                        post_rows.groupby("unit", sort=True)["treatment"].max().to_numpy()
                    )
                    confidence_hull = _exact_ri_confidence_hull(
                        (post - pre).to_numpy(), observed_treatment, assignment_matrix
                    )
                    covered_by_test = randomization_result.p_value >= 0.05
                    covered_by_inversion = confidence_hull["lower"] <= effect <= confidence_hull["upper"]
                    if covered_by_inversion != covered_by_test:
                        raise RuntimeError(
                            "confidence-set inversion disagrees with the exact test at the true effect"
                        )
                    randomization_ci_covered.append(covered_by_inversion)
                    randomization_ci_widths.append(
                        confidence_hull["upper"] - confidence_hull["lower"]
                    )
                    randomization_ci_components.append(confidence_hull["accepted_components"])

            scenarios.append(
                {
                    "clusters": clusters,
                    "treated_clusters": treated_clusters,
                    "control_clusters": clusters - treated_clusters,
                    "treated_share": treated_clusters / clusters,
                    "methods": {
                        name: _summarize(covered[name], widths[name], estimation_errors[name])
                        for name in covered
                    },
                    "exact_randomization_test": _randomization_summary(
                        assignment_count, randomization_p_values
                    ),
                    "exact_randomization_ci": _randomization_ci_summary(
                        assignment_count,
                        randomization_ci_covered,
                        randomization_ci_widths,
                        randomization_ci_components,
                    ),
                }
            )
    return {
        "study": "two-way fixed-effects DiD interval coverage with few treated clusters",
        "protocol": {
            "seed": seed,
            "replicates_per_scenario": replicates,
            "cluster_counts": list(cluster_counts),
            "periods": 4,
            "pre_periods": 2,
            "post_periods": 2,
            "true_effect": effect,
            "cluster_specific_linear_trend_sd": cluster_trend_sd,
            "individual_noise_sd": individual_noise_sd,
            "assignment": "complete randomization with an exact treated-cluster count",
            "estimator": "two-way fixed-effects DiD with CR1 standard error clustered by unit",
            "intervals": [
                "normal_1.96 uses the current estimator's normal critical value",
                "t_clusters_minus_1 uses the same CR1 standard error and t(cluster_count - 1)",
                "jackknife_t_clusters_minus_1 uses the delete-one-cluster jackknife standard error and t(cluster_count - 1)",
                "exact_randomization_ci is the convex hull of the exact two-sided sharp-null test inversion acceptance set",
            ],
            "exact_randomization_test": (
                "Applied only when fixed-count enumeration needs at most "
                f"{MAX_RANDOMIZATION_ASSIGNMENTS} assignments; it tests the sharp constant "
                "additive-effect null."
            ),
            "limits": [
                "Synthetic balanced panels only; each assignment cluster is one panel unit.",
                "Treatment effects are constant. Cluster-specific linear trend shocks are independent of randomized assignment.",
                "The jackknife comparison uses delete-one-cluster estimates of the balanced two-group change-score contrast; it is not a general correction for few treated clusters.",
                "This does not compare CR2 or wild cluster bootstrap methods.",
                "The exact randomization test applies only to the simulated fixed-count assignment and sharp constant-effect null.",
                "The exact randomization confidence set inverts that sharp-null test; its reported convex hull is conservative if the accepted set is disconnected.",
                "Results apply to this data-generating process and do not set a universal cluster threshold.",
            ],
        },
        "scenarios": scenarios,
    }


def render_markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Few-treated-cluster DiD interval study",
        "",
        f"{protocol['replicates_per_scenario']} replicates per scenario; seed `{protocol['seed']}`.",
        "The panel has four periods, with two pre-treatment and two post-treatment periods. Each",
        "assignment cluster is one panel unit. Treatment is assigned to an exact number of clusters.",
        f"The true constant effect is `{protocol['true_effect']}`. Cluster trend SD is",
        f"`{protocol['cluster_specific_linear_trend_sd']}` and observation-noise SD is",
        f"`{protocol['individual_noise_sd']}`.",
        "",
        "| Clusters | Treated | Controls | Method | Coverage | Wilson 95% | Mean error | Mean width |",
        "|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for scenario in result["scenarios"]:
        for method, values in scenario["methods"].items():
            low, high = values["wilson_95"]
            lines.append(
                f"| {scenario['clusters']} | {scenario['treated_clusters']} | "
                f"{scenario['control_clusters']} | `{method}` | "
                f"{values['coverage']:.3f} ({values['covered_replicates']}/"
                f"{values['successful_replicates']}) | {low:.3f}–{high:.3f} | "
                f"{values['mean_estimation_error']:.3f} | "
                f"{values['mean_interval_width']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Exact randomization test",
            "",
            "This test is included only when every fixed-count assignment can be enumerated.",
            "The rate is non-rejection of the known true sharp effect. It is test size, not power.",
            "",
            "| Clusters | Treated | Assignments | Non-rejection | Wilson 95% | Mean p-value |",
            "|---:|---:|---:|---:|---|---:|",
        ]
    )
    for scenario in result["scenarios"]:
        values = scenario["exact_randomization_test"]
        if values["tested_replicates"] == 0:
            continue
        low, high = values["wilson_95"]
        lines.append(
            f"| {scenario['clusters']} | {scenario['treated_clusters']} | "
            f"{values['assignment_count']} | "
            f"{values['nonrejection_rate_at_true_effect']:.3f} "
            f"({values['accepted_true_effect']}/{values['tested_replicates']}) | "
            f"{low:.3f}–{high:.3f} | {values['mean_p_value']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Exact randomization confidence sets",
            "",
            "Each set inverts the two-sided exact test over the constant additive-effect null.",
            "The reported interval is the convex hull of accepted values. A disconnected set has",
            "a conservative hull; the component count makes that visible.",
            "",
            "| Clusters | Treated | Assignments | Coverage | Wilson 95% | Mean hull width | Mean components |",
            "|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for scenario in result["scenarios"]:
        values = scenario["exact_randomization_ci"]
        if values["tested_replicates"] == 0:
            continue
        low, high = values["wilson_95"]
        lines.append(
            f"| {scenario['clusters']} | {scenario['treated_clusters']} | "
            f"{values['assignment_count']} | "
            f"{values['coverage']:.3f} ({values['covered_replicates']}/"
            f"{values['tested_replicates']}) | {low:.3f}–{high:.3f} | "
            f"{values['mean_hull_width']:.3f} | "
            f"{values['mean_accepted_components']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The normal interval uses the current CR1 standard error with a 1.96 critical value.",
            "The CR1 t interval uses the same standard error with `t(G − 1)`. The jackknife interval",
            "uses a delete-one-cluster standard error with the same t critical value. Wilson intervals",
            "show Monte Carlo uncertainty for coverage.",
            "",
            "## Limits",
            "",
            *[f"- {limit}" for limit in protocol["limits"]],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--clusters", type=int, nargs="+", default=[20, 40])
    parser.add_argument("--effect", type=float, default=2.0)
    parser.add_argument("--cluster-trend-sd", type=float, default=2.0)
    parser.add_argument("--individual-noise-sd", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()
    json_path = args.json_out.expanduser().absolute()
    markdown_path = args.markdown_out.expanduser().absolute()
    if json_path == markdown_path:
        parser.error("--json-out and --markdown-out must use different paths")
    if any(path.exists() or path.is_symlink() for path in (json_path, markdown_path)):
        parser.error("output files must not already exist")
    result = run_grid(
        replicates=args.replicates,
        cluster_counts=tuple(args.clusters),
        effect=args.effect,
        cluster_trend_sd=args.cluster_trend_sd,
        individual_noise_sd=args.individual_noise_sd,
        seed=args.seed,
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
