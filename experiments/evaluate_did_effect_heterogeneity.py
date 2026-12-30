"""Stress-test few-cluster DiD intervals under heterogeneous cluster effects."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dsal.causal.estimators import did
from experiments.evaluate_did_few_cluster_coverage import (
    MAX_RANDOMIZATION_ASSIGNMENTS,
    _cluster_jackknife_se,
    _exact_ri_confidence_hull,
    _fixed_count_assignment_matrix,
    _simulate_panel,
    _wilson,
)


def _simulate_heterogeneous_panel(
    rng: np.random.Generator,
    *,
    clusters: int,
    treated_clusters: int,
    mean_effect: float,
    effect_heterogeneity_sd: float,
    cluster_trend_sd: float,
    individual_noise_sd: float,
) -> tuple[pd.DataFrame, float]:
    """Add fixed, cluster-specific effects to a randomized panel."""
    panel = _simulate_panel(
        rng,
        clusters=clusters,
        treated_clusters=treated_clusters,
        effect=0.0,
        cluster_trend_sd=cluster_trend_sd,
        individual_noise_sd=individual_noise_sd,
    )
    effects = rng.normal(mean_effect, effect_heterogeneity_sd, size=clusters)
    unit_ids = panel["unit"].to_numpy(dtype=int)
    assigned = panel["treatment"].to_numpy(dtype=bool)
    panel = panel.copy()
    panel["outcome"] = panel["outcome"].to_numpy() + effects[unit_ids] * assigned
    return panel, float(effects.mean())


def _interval_summary(
    covered: list[bool], widths: list[float], errors: list[float]
) -> dict[str, Any]:
    successes = sum(covered)
    trials = len(covered)
    return {
        "replicates": trials,
        "covered": successes,
        "empirical_coverage": successes / trials,
        "wilson_95": list(_wilson(successes, trials)),
        "mean_estimation_error": float(np.mean(errors)),
        "mean_interval_width": float(np.mean(widths)),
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
            "replicates": 0,
            "status": (
                "not run because exact enumeration exceeds "
                f"{MAX_RANDOMIZATION_ASSIGNMENTS} assignments"
            ),
        }
    successes = sum(covered)
    finite_widths = [width for width in widths if math.isfinite(width)]
    return {
        "assignment_count": assignment_count,
        "replicates": len(covered),
        "covered": successes,
        "empirical_coverage_vs_finite_population_ate": successes / len(covered),
        "wilson_95": list(_wilson(successes, len(covered))),
        "mean_finite_hull_width": (float(np.mean(finite_widths)) if finite_widths else None),
        "unbounded_hull_count": len(widths) - len(finite_widths),
        "mean_accepted_components": float(np.mean(components)),
        "interpretation": (
            "diagnostic only: inversion assumes a constant additive effect and has no "
            "nominal coverage guarantee for the finite-population average under heterogeneity"
        ),
    }


def run_grid(
    *,
    replicates: int = 1000,
    cluster_counts: tuple[int, ...] = (20, 40),
    mean_effect: float = 2.0,
    effect_heterogeneity_sd: float = 5.0,
    cluster_trend_sd: float = 2.0,
    individual_noise_sd: float = 1.0,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Measure interval coverage for each replicate's finite-population ATE."""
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
    numeric: dict[str, float] = {}
    for name, value in (
        ("mean_effect", mean_effect),
        ("effect_heterogeneity_sd", effect_heterogeneity_sd),
        ("cluster_trend_sd", cluster_trend_sd),
        ("individual_noise_sd", individual_noise_sd),
    ):
        try:
            converted = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite") from exc
        if isinstance(value, bool) or not np.isfinite(converted):
            raise ValueError(f"{name} must be finite")
        numeric[name] = converted
    mean_effect = numeric["mean_effect"]
    effect_heterogeneity_sd = numeric["effect_heterogeneity_sd"]
    cluster_trend_sd = numeric["cluster_trend_sd"]
    individual_noise_sd = numeric["individual_noise_sd"]
    if effect_heterogeneity_sd <= 0:
        raise ValueError("effect_heterogeneity_sd must be greater than zero")
    if cluster_trend_sd < 0 or individual_noise_sd < 0:
        raise ValueError("noise standard deviations must be non-negative")

    scenarios: list[dict[str, Any]] = []
    for scenario_index, clusters in enumerate(cluster_counts):
        treated_counts = tuple(sorted({2, max(2, clusters // 5), clusters // 2}))
        for treated_clusters in treated_counts:
            if treated_clusters >= clusters - 1:
                continue
            assignment_count = math.comb(clusters, treated_clusters)
            assignments = (
                _fixed_count_assignment_matrix(clusters, treated_clusters)
                if assignment_count <= MAX_RANDOMIZATION_ASSIGNMENTS
                else None
            )
            method_covered: dict[str, list[bool]] = {
                "normal_1.96": [],
                "t_clusters_minus_1": [],
                "jackknife_t_clusters_minus_1": [],
            }
            method_widths = {name: [] for name in method_covered}
            method_errors = {name: [] for name in method_covered}
            ri_covered: list[bool] = []
            ri_widths: list[float] = []
            ri_components: list[int] = []

            for replicate in range(replicates):
                rng = np.random.default_rng([seed, scenario_index, treated_clusters, replicate])
                panel, finite_population_ate = _simulate_heterogeneous_panel(
                    rng,
                    clusters=clusters,
                    treated_clusters=treated_clusters,
                    mean_effect=mean_effect,
                    effect_heterogeneity_sd=effect_heterogeneity_sd,
                    cluster_trend_sd=cluster_trend_sd,
                    individual_noise_sd=individual_noise_sd,
                )
                fit = did(panel, "unit", "period", "treatment", "outcome")
                t_critical = float(stats.t.ppf(0.975, df=clusters - 1))
                jackknife_se = _cluster_jackknife_se(panel)
                intervals = {
                    "normal_1.96": (
                        fit.estimate - 1.96 * fit.se,
                        fit.estimate + 1.96 * fit.se,
                    ),
                    "t_clusters_minus_1": (
                        fit.estimate - t_critical * fit.se,
                        fit.estimate + t_critical * fit.se,
                    ),
                    "jackknife_t_clusters_minus_1": (
                        fit.estimate - t_critical * jackknife_se,
                        fit.estimate + t_critical * jackknife_se,
                    ),
                }
                for name, (lower, upper) in intervals.items():
                    method_covered[name].append(lower <= finite_population_ate <= upper)
                    method_widths[name].append(upper - lower)
                    method_errors[name].append(fit.estimate - finite_population_ate)

                if assignments is not None:
                    pre = (
                        panel.loc[panel["period"] < 2].groupby("unit", sort=True)["outcome"].mean()
                    )
                    post_rows = panel.loc[panel["period"] >= 2]
                    post = post_rows.groupby("unit", sort=True)["outcome"].mean()
                    observed_treatment = (
                        post_rows.groupby("unit", sort=True)["treatment"].max().to_numpy()
                    )
                    hull = _exact_ri_confidence_hull(
                        (post - pre).to_numpy(), observed_treatment, assignments
                    )
                    ri_covered.append(hull["lower"] <= finite_population_ate <= hull["upper"])
                    ri_widths.append(hull["upper"] - hull["lower"])
                    ri_components.append(hull["accepted_components"])

            scenarios.append(
                {
                    "clusters": clusters,
                    "treated_clusters": treated_clusters,
                    "control_clusters": clusters - treated_clusters,
                    "assignment_count": assignment_count,
                    "methods": {
                        name: _interval_summary(
                            method_covered[name], method_widths[name], method_errors[name]
                        )
                        for name in method_covered
                    },
                    "sharp_null_randomization_interval": _randomization_ci_summary(
                        assignment_count, ri_covered, ri_widths, ri_components
                    ),
                }
            )

    return {
        "study": "few-treated-cluster DiD interval stress test under heterogeneous effects",
        "protocol": {
            "seed": seed,
            "replicates_per_scenario": replicates,
            "cluster_counts": list(cluster_counts),
            "periods": 4,
            "pre_periods": 2,
            "post_periods": 2,
            "treatment_effect_distribution": "independent Normal(mean_effect, effect_heterogeneity_sd^2) by cluster",
            "mean_effect": mean_effect,
            "effect_heterogeneity_sd": effect_heterogeneity_sd,
            "target_estimand": "finite-population average cluster treatment effect per replicate",
            "cluster_specific_linear_trend_sd": cluster_trend_sd,
            "individual_noise_sd": individual_noise_sd,
            "assignment": "complete randomization with an exact treated-cluster count",
            "nominal_interval_level": 0.95,
            "max_exact_randomization_assignments": MAX_RANDOMIZATION_ASSIGNMENTS,
            "intervals": [
                "normal_1.96 uses the current CR1 standard error and a normal critical value",
                "t_clusters_minus_1 uses the current CR1 standard error and t(cluster_count - 1)",
                "jackknife_t_clusters_minus_1 uses a delete-one-cluster standard error and t(cluster_count - 1)",
                "sharp_null_randomization_interval inverts a constant-additive-effect test; its ATE coverage is descriptive only under heterogeneous effects",
            ],
            "limits": [
                "Synthetic balanced panels only; each assignment cluster is one panel unit.",
                "Treatment effects vary by cluster and are independent of randomized assignment.",
                "The sharp-null randomization interval does not provide nominal coverage for the finite-population average under heterogeneous effects.",
                "The jackknife interval is not a general correction for few treated clusters.",
                "This study does not compare CR2, wild cluster bootstrap, or weak-null randomization methods.",
                "Results apply only to the specified data-generating process and do not set a universal cluster threshold.",
            ],
        },
        "scenarios": scenarios,
    }


def render_markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Few-treated-cluster DiD under heterogeneous effects",
        "",
        f"{protocol['replicates_per_scenario']} replicates per scenario; seed `{protocol['seed']}`.",
        f"Cluster effects use a normal distribution with mean {protocol['mean_effect']} and "
        f"SD {protocol['effect_heterogeneity_sd']}. Each panel has four periods,",
        "with two pre-treatment and two post-treatment periods. Assignment fixes the treated cluster count.",
        "The target is the finite-population average cluster effect in each replicate.",
        "",
        "## Conventional interval coverage",
        "",
        "Coverage is against the finite-population average effect. Wilson intervals show Monte Carlo",
        "uncertainty. These results are conditional on this synthetic design.",
        "",
        "| Clusters | Treated | Controls | Method | Coverage | Wilson 95% | Mean error | Mean width |",
        "|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for scenario in result["scenarios"]:
        for method in (
            "normal_1.96",
            "t_clusters_minus_1",
            "jackknife_t_clusters_minus_1",
        ):
            values = scenario["methods"][method]
            low, high = values["wilson_95"]
            lines.append(
                f"| {scenario['clusters']} | {scenario['treated_clusters']} | "
                f"{scenario['control_clusters']} | `{method}` | "
                f"{values['empirical_coverage']:.3f} ({values['covered']}/"
                f"{values['replicates']}) | {low:.3f}–{high:.3f} | "
                f"{values['mean_estimation_error']:.3f} | "
                f"{values['mean_interval_width']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Constant-effect randomization interval diagnostic",
            "",
            "The interval inverts a sharp constant-additive-effect null. Under heterogeneous effects,",
            "its empirical coverage below is a stress-test diagnostic against the average effect; it",
            "does not have a nominal coverage guarantee for that estimand.",
            "",
            "| Clusters | Treated | Assignments | Coverage vs. finite-population ATE | Wilson 95% | Mean finite hull width | Unbounded sets | Mean components |",
            "|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for scenario in result["scenarios"]:
        values = scenario["sharp_null_randomization_interval"]
        if values["replicates"] == 0:
            continue
        low, high = values["wilson_95"]
        width = values["mean_finite_hull_width"]
        width_text = "not available" if width is None else f"{width:.3f}"
        lines.append(
            f"| {scenario['clusters']} | {scenario['treated_clusters']} | "
            f"{values['assignment_count']} | "
            f"{values['empirical_coverage_vs_finite_population_ate']:.3f} "
            f"({values['covered']}/{values['replicates']}) | {low:.3f}–{high:.3f} | "
            f"{width_text} | {values['unbounded_hull_count']} | "
            f"{values['mean_accepted_components']:.3f} |"
        )
    lines.extend(["", "## Limits", "", *[f"- {item}" for item in protocol["limits"]], ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--clusters", type=int, nargs="+", default=[20, 40])
    parser.add_argument("--mean-effect", type=float, default=2.0)
    parser.add_argument("--effect-heterogeneity-sd", type=float, default=5.0)
    parser.add_argument("--cluster-trend-sd", type=float, default=2.0)
    parser.add_argument("--individual-noise-sd", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261231)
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
        mean_effect=args.mean_effect,
        effect_heterogeneity_sd=args.effect_heterogeneity_sd,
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
