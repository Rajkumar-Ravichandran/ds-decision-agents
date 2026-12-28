"""Test row-weighted and cluster-weighted ATE targets under size-dependent effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from dsal.causal.estimators import cross_fitted_aipw
from experiments.evaluate_cluster_size_imbalance import (
    DEFAULT_CLUSTER_COUNTS,
    SIZE_PROFILES,
    _simulate,
    _summarize,
)


def run_grid(
    replicates: int = 500,
    cluster_counts: tuple[int, ...] = DEFAULT_CLUSTER_COUNTS,
    size_profiles: tuple[str, ...] = tuple(SIZE_PROFILES),
    seed: int = 20261228,
) -> dict[str, Any]:
    """Compare AIPW with both ATE targets when larger clusters have larger effects."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if not isinstance(cluster_counts, tuple) or not cluster_counts:
        raise ValueError("cluster_counts must be a non-empty tuple")
    if any(
        isinstance(count, bool) or not isinstance(count, int) or count < 20 or count % 2
        for count in cluster_counts
    ):
        raise ValueError("each cluster count must be an even integer of at least 20")
    if len(set(cluster_counts)) != len(cluster_counts):
        raise ValueError("cluster_counts must not contain duplicates")
    if not isinstance(size_profiles, tuple) or not size_profiles:
        raise ValueError("size_profiles must be a non-empty tuple")
    if any(not isinstance(profile, str) or profile not in SIZE_PROFILES for profile in size_profiles):
        raise ValueError("size_profiles must use equal, moderate, or severe")
    if len(set(size_profiles)) != len(size_profiles):
        raise ValueError("size_profiles must not contain duplicates")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    scenarios: list[dict[str, Any]] = []
    scenario_index = 0
    for n_clusters in cluster_counts:
        for profile_name in size_profiles:
            sizes = SIZE_PROFILES[profile_name]
            effects = tuple(2.0 + 0.5 * size for size in sizes)
            target_row_ate = sum(size * effect for size, effect in zip(sizes, effects, strict=True)) / sum(sizes)
            target_cluster_ate = float(np.mean(effects))
            rows_by_method: dict[str, list[dict[str, Any]]] = {
                "iid_standard_error": [],
                "cluster_robust_standard_error": [],
            }
            for replicate in range(replicates):
                scenario_seed = seed + scenario_index * 1_000_003
                rng = np.random.default_rng([scenario_seed, replicate])
                data = _simulate(
                    rng,
                    n_clusters=n_clusters,
                    size_profile=sizes,
                    effect=2.0,
                    cluster_shock_sd=3.0,
                    individual_noise_sd=0.5,
                    size_heterogeneous_effect=True,
                )
                for method, cluster in (
                    ("iid_standard_error", None),
                    ("cluster_robust_standard_error", "cluster"),
                ):
                    try:
                        estimate = cross_fitted_aipw(
                            data,
                            treatment="treatment",
                            outcome="outcome",
                            covariates=[],
                            seed=scenario_seed + replicate,
                            cluster=cluster,
                        )
                        rows_by_method[method].append(
                            {
                                "estimate": estimate.estimate,
                                "truth": target_row_ate,
                                "cluster_truth": target_cluster_ate,
                                "covered": estimate.ci_low <= target_row_ate <= estimate.ci_high,
                                "width": estimate.ci_high - estimate.ci_low,
                                "error": None,
                            }
                        )
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        rows_by_method[method].append(
                            {
                                "estimate": None,
                                "truth": target_row_ate,
                                "cluster_truth": target_cluster_ate,
                                "covered": False,
                                "width": None,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
            summarized = {}
            for method, rows in rows_by_method.items():
                metrics = _summarize(rows)
                successful = [row for row in rows if row["error"] is None]
                cluster_errors = [row["estimate"] - row["cluster_truth"] for row in successful]
                metrics["bias_vs_cluster_weighted_ate"] = (
                    float(np.mean(cluster_errors)) if cluster_errors else None
                )
                summarized[method] = metrics
            scenarios.append(
                {
                    "protocol": {
                        "clusters": n_clusters,
                        "size_profile": profile_name,
                        "cluster_sizes": list(sizes),
                        "cluster_effects": list(effects),
                        "row_weighted_ate": target_row_ate,
                        "cluster_weighted_ate": target_cluster_ate,
                        "row_minus_cluster_ate": target_row_ate - target_cluster_ate,
                        "sample_size": n_clusters * sum(sizes) // len(sizes),
                    },
                    "results": summarized,
                }
            )
            scenario_index += 1
    return {
        "protocol": {
            "seed": seed,
            "replicates_per_scenario": replicates,
            "cluster_counts": list(cluster_counts),
            "size_profiles": list(size_profiles),
            "effect_function": "cluster ATE = 2 + 0.5 * cluster size",
            "assignment": "complete randomization of half the clusters to each arm",
            "estimand_for_coverage": "row-weighted ATE across all rows",
            "limits": [
                "Synthetic randomized data only; no confounding or nuisance-model stress test.",
                "Effects depend only on the two fixed cluster-size values in each profile.",
                "Each profile has equal numbers of small and large clusters; arbitrary size distributions are not tested.",
                "Coverage is conditional on successful estimates and is not adjusted across scenarios.",
                "The cluster method uses grouped cross-fitting and CR1 with a t reference; no alternative small-sample correction is tested.",
            ],
        },
        "scenarios": scenarios,
    }


def markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Clustered AIPW estimands with size-dependent effects",
        "",
        f"{protocol['replicates_per_scenario']} replicates per scenario; seed `{protocol['seed']}`.",
        "",
        "The true cluster effect is `2 + 0.5 × cluster size`. Each profile has equal numbers of "
        "the two cluster sizes. The row-weighted ATE weights each cluster by its row count; the "
        "cluster-weighted ATE gives every cluster equal weight. AIPW coverage is scored against "
        "the row-weighted ATE because the estimator averages row-level scores. The report also "
        "shows bias against the cluster-weighted target to expose estimand mismatch.",
        "",
        "| Clusters | Profile | Sizes | Row ATE | Cluster ATE | Difference | Method | Successful | Coverage of row ATE | Wilson 95% | Bias vs row ATE | Bias vs cluster ATE |",
        "|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for scenario in result["scenarios"]:
        design = scenario["protocol"]
        for method, metrics in scenario["results"].items():
            interval = metrics["coverage_wilson_95"]
            interval_text = f"{interval[0]:.3f}–{interval[1]:.3f}" if interval else "n/a"
            coverage = metrics["coverage"]
            coverage_text = (
                f"{coverage:.3f} ({metrics['covered']}/{metrics['successful']})"
                if coverage is not None
                else "n/a"
            )
            bias_row = metrics["bias"]
            bias_cluster = metrics["bias_vs_cluster_weighted_ate"]
            bias_row_text = f"{bias_row:.3f}" if bias_row is not None else "n/a"
            bias_cluster_text = f"{bias_cluster:.3f}" if bias_cluster is not None else "n/a"
            lines.append(
                f"| {design['clusters']} | {design['size_profile']} | "
                f"{design['cluster_sizes'][0]}/{design['cluster_sizes'][1]} | "
                f"{design['row_weighted_ate']:.3f} | {design['cluster_weighted_ate']:.3f} | "
                f"{design['row_minus_cluster_ate']:.3f} | {method} | "
                f"{metrics['successful']}/{metrics['replicates']} | {coverage_text} | "
                f"{interval_text} | {bias_row_text} | {bias_cluster_text} |"
            )
    cluster_scenarios = [
        scenario
        for scenario in result["scenarios"]
        if scenario["results"]["cluster_robust_standard_error"]["coverage"] is not None
    ]
    cluster_coverages = [
        scenario["results"]["cluster_robust_standard_error"]["coverage"]
        for scenario in cluster_scenarios
    ]
    outside_nominal = []
    for scenario in cluster_scenarios:
        interval = scenario["results"]["cluster_robust_standard_error"]["coverage_wilson_95"]
        if interval and not interval[0] <= 0.95 <= interval[1]:
            outside_nominal.append((scenario, interval))
    lines.extend(["", "## Interpretation", ""])
    if cluster_coverages:
        lines.append(
            f"Cluster-robust coverage ranged from {min(cluster_coverages):.3f} to "
            f"{max(cluster_coverages):.3f}. Pointwise Wilson 95% intervals included nominal "
            f"95% coverage in {len(cluster_scenarios) - len(outside_nominal)} of "
            f"{len(cluster_scenarios)} scenarios."
        )
    else:
        lines.append("No cluster-robust estimate succeeded, so coverage was not evaluable.")
    for scenario, interval in outside_nominal:
        design = scenario["protocol"]
        metrics = scenario["results"]["cluster_robust_standard_error"]
        lines.append(
            f"The {design['clusters']}-cluster {design['size_profile']} profile had coverage "
            f"{metrics['coverage']:.3f} ({metrics['covered']}/{metrics['successful']}); its "
            f"pointwise Wilson interval was {interval[0]:.3f}–{interval[1]:.3f}."
        )
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {limit}" for limit in protocol["limits"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--clusters", type=int, nargs="+", default=list(DEFAULT_CLUSTER_COUNTS))
    parser.add_argument("--size-profiles", nargs="+", choices=tuple(SIZE_PROFILES), default=list(SIZE_PROFILES))
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    result = run_grid(args.replicates, tuple(args.clusters), tuple(args.size_profiles), args.seed)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
