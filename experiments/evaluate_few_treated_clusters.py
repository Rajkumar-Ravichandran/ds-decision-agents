"""Measure clustered AIPW coverage as treated-cluster counts become small."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dsal.causal.estimators import cross_fitted_aipw
from dsal.causal.randomization import cluster_randomization_test
from experiments.evaluate_cluster_size_imbalance import _summarize, _wilson

DEFAULT_TREATED_CLUSTER_COUNTS = (2, 4, 10)


def _simulate(
    rng: np.random.Generator,
    *,
    n_clusters: int,
    treated_clusters: int,
    rows_per_cluster: int,
    effect: float,
    cluster_shock_sd: float,
    individual_noise_sd: float,
) -> pd.DataFrame:
    assignment = np.zeros(n_clusters, dtype=int)
    assignment[rng.choice(n_clusters, size=treated_clusters, replace=False)] = 1
    cluster = np.repeat(np.arange(n_clusters), rows_per_cluster)
    treatment = np.repeat(assignment, rows_per_cluster)
    shocks = np.repeat(rng.normal(0.0, cluster_shock_sd, size=n_clusters), rows_per_cluster)
    outcome = effect * treatment + shocks + rng.normal(0.0, individual_noise_sd, size=len(cluster))
    return pd.DataFrame({"cluster": cluster, "treatment": treatment, "outcome": outcome})


def run_grid(
    replicates: int = 1000,
    n_clusters: int = 20,
    treated_cluster_counts: tuple[int, ...] = DEFAULT_TREATED_CLUSTER_COUNTS,
    rows_per_cluster: int = 4,
    effect: float = 2.0,
    cluster_shock_sd: float = 3.0,
    individual_noise_sd: float = 0.5,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Compare row-iid and cluster-robust intervals under fixed-count randomization."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 4:
        raise ValueError("n_clusters must be an integer of at least 4")
    if not isinstance(treated_cluster_counts, tuple) or not treated_cluster_counts:
        raise ValueError("treated_cluster_counts must be a non-empty tuple")
    if any(
        isinstance(count, bool) or not isinstance(count, int) or count < 2 or count > n_clusters - 2
        for count in treated_cluster_counts
    ):
        raise ValueError("each treated-cluster count must leave at least 2 clusters in each arm")
    if len(set(treated_cluster_counts)) != len(treated_cluster_counts):
        raise ValueError("treated_cluster_counts must not contain duplicates")
    if (
        isinstance(rows_per_cluster, bool)
        or not isinstance(rows_per_cluster, int)
        or rows_per_cluster < 2
    ):
        raise ValueError("rows_per_cluster must be an integer of at least 2")
    numeric_values = {}
    for name, value in (
        ("effect", effect),
        ("cluster_shock_sd", cluster_shock_sd),
        ("individual_noise_sd", individual_noise_sd),
    ):
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite") from exc
        if isinstance(value, bool) or not np.isfinite(numeric):
            raise ValueError(f"{name} must be finite")
        numeric_values[name] = numeric
    effect = numeric_values["effect"]
    cluster_shock_sd = numeric_values["cluster_shock_sd"]
    individual_noise_sd = numeric_values["individual_noise_sd"]
    if cluster_shock_sd < 0 or individual_noise_sd < 0:
        raise ValueError("noise standard deviations must be non-negative")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    scenarios = []
    for scenario_index, treated_clusters in enumerate(treated_cluster_counts):
        rows_by_method: dict[str, list[dict[str, Any]]] = {
            "iid_standard_error": [],
            "cluster_robust_standard_error": [],
        }
        randomization_rows: list[dict[str, Any]] = []
        scenario_seed = seed + scenario_index * 1_000_003
        for replicate in range(replicates):
            rng = np.random.default_rng([scenario_seed, replicate])
            data = _simulate(
                rng,
                n_clusters=n_clusters,
                treated_clusters=treated_clusters,
                rows_per_cluster=rows_per_cluster,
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
                        folds=2,
                        seed=scenario_seed + replicate,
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
            randomization_at_truth = cluster_randomization_test(
                data,
                treatment="treatment",
                outcome="outcome",
                cluster="cluster",
                null_effect=effect,
            )
            randomization_at_zero = cluster_randomization_test(
                data,
                treatment="treatment",
                outcome="outcome",
                cluster="cluster",
                null_effect=0.0,
            )
            randomization_rows.append(
                {
                    "p_value_at_truth": randomization_at_truth.p_value,
                    "accepted_true_effect": randomization_at_truth.p_value > 0.05,
                    "p_value_at_zero": randomization_at_zero.p_value,
                    "rejects_zero_effect": randomization_at_zero.p_value <= 0.05,
                    "assignments_enumerated": randomization_at_truth.assignments_enumerated,
                }
            )
        accepted = sum(row["accepted_true_effect"] for row in randomization_rows)
        rejects_zero = sum(row["rejects_zero_effect"] for row in randomization_rows)
        scenarios.append(
            {
                "protocol": {
                    "clusters": n_clusters,
                    "treated_clusters": treated_clusters,
                    "control_clusters": n_clusters - treated_clusters,
                    "treated_cluster_share": treated_clusters / n_clusters,
                    "rows_per_cluster": rows_per_cluster,
                    "sample_size": n_clusters * rows_per_cluster,
                },
                "results": {method: _summarize(rows) for method, rows in rows_by_method.items()},
                "exact_randomization_test": {
                    "replicates": len(randomization_rows),
                    "assignments_enumerated": randomization_rows[0]["assignments_enumerated"],
                    "alpha": 0.05,
                    "method": "exact fixed-count cluster randomization test of a sharp additive-effect null",
                    "at_true_effect": {
                        "null_effect": effect,
                        "accepted": accepted,
                        "nonrejection_rate": accepted / len(randomization_rows),
                        "wilson_95": _wilson(accepted, len(randomization_rows)),
                        "mean_p_value": float(
                            np.mean([row["p_value_at_truth"] for row in randomization_rows])
                        ),
                    },
                    "at_zero_effect": {
                        "null_effect": 0.0,
                        "rejected": rejects_zero,
                        "rejection_rate": rejects_zero / len(randomization_rows),
                        "wilson_95": _wilson(rejects_zero, len(randomization_rows)),
                        "mean_p_value": float(
                            np.mean([row["p_value_at_zero"] for row in randomization_rows])
                        ),
                    },
                },
            }
        )
    return {
        "protocol": {
            "seed": seed,
            "replicates_per_scenario": replicates,
            "cluster_counts": n_clusters,
            "treated_cluster_counts": list(treated_cluster_counts),
            "rows_per_cluster": rows_per_cluster,
            "folds": 2,
            "true_average_treatment_effect": effect,
            "cluster_shock_sd": cluster_shock_sd,
            "individual_noise_sd": individual_noise_sd,
            "assignment": "complete randomization with an exact treated-cluster count",
            "estimand": "row-weighted ATE; cluster sizes and treatment effects are constant",
            "limits": [
                "Synthetic randomized data only; treatment is not confounded with cluster shocks.",
                "Cluster sizes and treatment effects are constant; this isolates treated-cluster count.",
                "The cluster method uses CR1 with a t reference and cluster-count minus one degrees of freedom.",
                "Coverage is conditional on successful estimates and does not validate other designs.",
                "The exact randomization test is valid for a sharp constant additive-effect null under complete fixed-count cluster randomization; it is not a general test of an average-effect null.",
            ],
        },
        "scenarios": scenarios,
    }


def markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Few-treated-cluster AIPW coverage",
        "",
        f"{protocol['replicates_per_scenario']} replicates per scenario; seed `{protocol['seed']}`.",
        "",
        "Each replicate randomizes an exact number of clusters to treatment. All clusters have "
        f"{protocol['rows_per_cluster']} rows, and every treated row has effect "
        f"`{protocol['true_average_treatment_effect']}`. The shared cluster shock has SD "
        f"`{protocol['cluster_shock_sd']}`. Both methods use two-fold cross-fitting. The "
        "clustered method keeps each cluster in one fold; the iid method splits rows and is a "
        "deliberately misspecified reference. Coverage is scored against the known row-weighted "
        "ATE.",
        "",
        "| Treated clusters | Control clusters | Method | Successful | Coverage | Wilson 95% | Bias | Mean interval width |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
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
            bias = f"{metrics['bias']:.3f}" if metrics["bias"] is not None else "n/a"
            width = (
                f"{metrics['mean_interval_width']:.3f}"
                if metrics["mean_interval_width"] is not None
                else "n/a"
            )
            lines.append(
                f"| {design['treated_clusters']} | {design['control_clusters']} | {method} | "
                f"{metrics['successful']}/{metrics['replicates']} | {coverage_text} | "
                f"{interval_text} | {bias} | {width} |"
            )
    lines.extend(
        [
            "",
            "The exact randomization test below reports non-rejection of the known sharp null effect. "
            "This is a test acceptance rate, not confidence-interval coverage.",
            "",
            "| Treated clusters | Control clusters | Exact assignments | Non-rejection rate at true effect | Wilson 95% | Mean p-value |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scenario in result["scenarios"]:
        design = scenario["protocol"]
        test = scenario["exact_randomization_test"]
        truth_test = test["at_true_effect"]
        interval = truth_test["wilson_95"]
        interval_text = f"{interval[0]:.3f}–{interval[1]:.3f}" if interval else "n/a"
        lines.append(
            f"| {design['treated_clusters']} | {design['control_clusters']} | "
            f"{test['assignments_enumerated']} | {truth_test['nonrejection_rate']:.3f} | "
            f"{interval_text} | {truth_test['mean_p_value']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The next table reports power against the zero-effect sharp null when the simulated "
            "effect is nonzero. It is type-I rejection rate when the simulated effect is zero.",
            "",
            "| Treated clusters | Control clusters | Simulated effect | Zero-null rejection rate | Wilson 95% | Mean p-value |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scenario in result["scenarios"]:
        design = scenario["protocol"]
        test = scenario["exact_randomization_test"]["at_zero_effect"]
        interval = test["wilson_95"]
        interval_text = f"{interval[0]:.3f}–{interval[1]:.3f}" if interval else "n/a"
        lines.append(
            f"| {design['treated_clusters']} | {design['control_clusters']} | "
            f"{protocol['true_average_treatment_effect']:.3f} | {test['rejection_rate']:.3f} | "
            f"{interval_text} | {test['mean_p_value']:.3f} |"
        )
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {item}" for item in protocol["limits"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--clusters", type=int, default=20)
    parser.add_argument(
        "--treated-clusters",
        type=int,
        nargs="+",
        default=list(DEFAULT_TREATED_CLUSTER_COUNTS),
    )
    parser.add_argument("--rows-per-cluster", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    result = run_grid(
        args.replicates,
        args.clusters,
        tuple(args.treated_clusters),
        args.rows_per_cluster,
        seed=args.seed,
    )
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
