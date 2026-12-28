"""Measure clustered AIPW coverage under unequal cluster sizes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dsal.causal.estimators import cross_fitted_aipw

SIZE_PROFILES = {
    "equal": (4, 4),
    "moderate": (2, 6),
    "severe": (1, 7),
}
DEFAULT_CLUSTER_COUNTS = (20, 40, 80, 200)


def _wilson(successes: int, trials: int) -> list[float] | None:
    if trials == 0:
        return None
    z = 1.959963984540054
    rate = successes / trials
    denominator = 1 + z**2 / trials
    center = (rate + z**2 / (2 * trials)) / denominator
    radius = z * np.sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2)) / denominator
    return [float(center - radius), float(center + radius)]


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if row["error"] is None]
    errors = [row["estimate"] - row["truth"] for row in successful]
    covered = sum(row["covered"] for row in successful)
    widths = [row["width"] for row in successful]
    attempted = len(rows)
    n_success = len(successful)
    return {
        "replicates": attempted,
        "successful": n_success,
        "failures": attempted - n_success,
        "success_rate": n_success / attempted if attempted else None,
        "covered": covered,
        "coverage": covered / n_success if n_success else None,
        "coverage_wilson_95": _wilson(covered, n_success),
        "bias": float(np.mean(errors)) if errors else None,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "mean_interval_width": float(np.mean(widths)) if widths else None,
    }


def _simulate(
    rng: np.random.Generator,
    *,
    n_clusters: int,
    size_profile: tuple[int, int],
    effect: float,
    cluster_shock_sd: float,
    individual_noise_sd: float,
    size_heterogeneous_effect: bool = False,
) -> pd.DataFrame:
    sizes = np.tile(size_profile, n_clusters // 2)
    rng.shuffle(sizes)
    cluster_treatment = np.zeros(n_clusters, dtype=int)
    cluster_treatment[: n_clusters // 2] = 1
    rng.shuffle(cluster_treatment)
    cluster_ids = np.repeat(np.arange(n_clusters), sizes)
    treatment = np.repeat(cluster_treatment, sizes)
    cluster_shock = rng.normal(0.0, cluster_shock_sd, size=n_clusters)
    outcome = (
        np.repeat(
            (2.0 + 0.5 * sizes if size_heterogeneous_effect else effect) * cluster_treatment,
            sizes,
        )
        + np.repeat(cluster_shock, sizes)
        + rng.normal(0.0, individual_noise_sd, size=len(cluster_ids))
    )
    return pd.DataFrame({"cluster": cluster_ids, "treatment": treatment, "outcome": outcome})


def run_grid(
    replicates: int = 1000,
    cluster_counts: tuple[int, ...] = DEFAULT_CLUSTER_COUNTS,
    size_profiles: tuple[str, ...] = tuple(SIZE_PROFILES),
    seed: int = 20261229,
) -> dict[str, Any]:
    """Compare equal, moderate, and severe imbalance at a fixed mean cluster size of four."""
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

    effect = 2.0
    cluster_shock_sd = 3.0
    individual_noise_sd = 0.5
    scenarios: list[dict[str, Any]] = []
    scenario_index = 0
    for n_clusters in cluster_counts:
        for profile_name in size_profiles:
            profile = SIZE_PROFILES[profile_name]
            rows_by_method: dict[str, list[dict[str, Any]]] = {
                "iid_standard_error": [],
                "cluster_robust_standard_error": [],
            }
            for replicate in range(replicates):
                rng = np.random.default_rng([seed + scenario_index * 1_000_003, replicate])
                data = _simulate(
                    rng,
                    n_clusters=n_clusters,
                    size_profile=profile,
                    effect=effect,
                    cluster_shock_sd=cluster_shock_sd,
                    individual_noise_sd=individual_noise_sd,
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
                            seed=seed + scenario_index * 1_000_003 + replicate,
                            cluster=cluster,
                        )
                        rows_by_method[method].append(
                            {
                                "estimate": estimate.estimate,
                                "truth": effect,
                                "covered": estimate.ci_low <= effect <= estimate.ci_high,
                                "width": estimate.ci_high - estimate.ci_low,
                                "error": None,
                            }
                        )
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        rows_by_method[method].append(
                            {
                                "estimate": None,
                                "truth": effect,
                                "covered": False,
                                "width": None,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
            scenarios.append(
                {
                    "protocol": {
                        "clusters": n_clusters,
                        "size_profile": profile_name,
                        "cluster_sizes": list(profile),
                        "size_ratio": max(profile) / min(profile),
                        "mean_rows_per_cluster": sum(profile) / len(profile),
                        "sample_size": n_clusters * sum(profile) // len(profile),
                        "estimand": "row-weighted ATE under a constant treatment effect",
                    },
                    "results": {method: _summarize(rows) for method, rows in rows_by_method.items()},
                }
            )
            scenario_index += 1
    return {
        "protocol": {
            "seed": seed,
            "replicates_per_scenario": replicates,
            "cluster_counts": list(cluster_counts),
            "size_profiles": {
                name: {"cluster_sizes": list(SIZE_PROFILES[name]), "ratio": max(SIZE_PROFILES[name]) / min(SIZE_PROFILES[name])}
                for name in size_profiles
            },
            "true_average_treatment_effect": effect,
            "cluster_shock_sd": cluster_shock_sd,
            "individual_noise_sd": individual_noise_sd,
            "assignment": "complete randomization of half the clusters to each arm",
            "design": "fixed total sample size within each cluster count; cluster sizes vary by profile",
            "limits": [
                "Synthetic randomized data only; no confounding or nuisance-model stress test.",
                "Treatment effects are constant, so row-weighted and cluster-weighted ATEs are equal.",
                "Cluster sizes are balanced counts of two sizes; arbitrary size distributions are not tested.",
                "Coverage is conditional on successful estimates and describes these designs only.",
                "Wilson intervals are pointwise and are not adjusted for the 12 scenario comparisons.",
                "The cluster method uses grouped cross-fitting and CR1 with a t reference; no alternative small-sample correction is tested.",
            ],
        },
        "scenarios": scenarios,
    }


def markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Cluster-size imbalance for clustered AIPW",
        "",
        f"{protocol['replicates_per_scenario']} replicates per scenario; seed `{protocol['seed']}`.",
        "",
        "Each profile keeps the mean cluster size at four. The profile sizes are assigned to clusters "
        "at random, then half of the clusters are assigned to treatment. The outcome has a constant "
        "ATE and an independent cluster shock. Total sample size stays fixed within each cluster count. "
        "The iid interval is a deliberately misspecified reference. The cluster interval uses grouped "
        "cross-fitting, CR1, and a t reference with clusters minus one degrees of freedom.",
        "",
        "| Clusters | Profile | Sizes | Ratio | Method | Successful | Coverage | Wilson 95% | Bias | Mean width |",
        "|---:|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for scenario in result["scenarios"]:
        design = scenario["protocol"]
        for method, metrics in scenario["results"].items():
            ci = metrics["coverage_wilson_95"]
            ci_text = f"{ci[0]:.3f}–{ci[1]:.3f}" if ci else "n/a"
            coverage = metrics["coverage"]
            coverage_text = (
                f"{coverage:.3f} ({metrics['covered']}/{metrics['successful']})"
                if coverage is not None
                else "n/a"
            )
            bias = f"{metrics['bias']:.3f}" if metrics["bias"] is not None else "n/a"
            width = (
                f"{metrics['mean_interval_width']:.3f}"
                if metrics["mean_interval_width"] is not None
                else "n/a"
            )
            lines.append(
                f"| {design['clusters']} | {design['size_profile']} | "
                f"{design['cluster_sizes'][0]}/{design['cluster_sizes'][1]} | "
                f"{design['size_ratio']:.1f} | {method} | "
                f"{metrics['successful']}/{metrics['replicates']} | {coverage_text} | "
                f"{ci_text} | {bias} | {width} |"
            )
    cluster_rows = [
        scenario
        for scenario in result["scenarios"]
        if scenario["results"]["cluster_robust_standard_error"]["coverage"] is not None
    ]
    coverage_values = [
        scenario["results"]["cluster_robust_standard_error"]["coverage"]
        for scenario in cluster_rows
    ]
    outside_nominal = []
    for scenario in cluster_rows:
        interval = scenario["results"]["cluster_robust_standard_error"]["coverage_wilson_95"]
        if interval and not interval[0] <= 0.95 <= interval[1]:
            outside_nominal.append((scenario, interval))
    lines.extend(["", "## Interpretation", ""])
    if coverage_values:
        lines.append(
            f"Cluster-robust coverage ranged from {min(coverage_values):.3f} to "
            f"{max(coverage_values):.3f}. Pointwise Wilson 95% intervals included nominal "
            f"95% coverage in {len(cluster_rows) - len(outside_nominal)} of {len(cluster_rows)} "
            "scenarios."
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
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--clusters", type=int, nargs="+", default=list(DEFAULT_CLUSTER_COUNTS))
    parser.add_argument("--size-profiles", nargs="+", choices=tuple(SIZE_PROFILES), default=list(SIZE_PROFILES))
    parser.add_argument("--seed", type=int, default=20261229)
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
