"""Compare iid and cluster-robust AIPW intervals under cluster randomization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dsal.causal.estimators import cross_fitted_aipw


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
    standard_errors = [row["se"] for row in successful]
    widths = [row["width"] for row in successful]
    attempted = len(rows)
    success_count = len(successful)
    failure_count = attempted - success_count
    return {
        "replicates": attempted,
        "attempted_count": attempted,
        "successful": success_count,
        "success_count": success_count,
        "failures": failure_count,
        "failure_count": failure_count,
        "failure_rate": failure_count / attempted if attempted else None,
        "success_rate": success_count / attempted if attempted else None,
        "covered": covered,
        "coverage": covered / success_count if successful else None,
        "coverage_wilson_95": _wilson(covered, success_count),
        "successful_and_covered_rate": covered / attempted if attempted else None,
        "bias": float(np.mean(errors)) if errors else None,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "mean_standard_error": float(np.mean(standard_errors)) if standard_errors else None,
        "mean_interval_width": float(np.mean(widths)) if widths else None,
    }


def _simulate(
    rng: np.random.Generator,
    *,
    n_clusters: int,
    rows_per_cluster: int,
    effect: float,
    cluster_shock_sd: float,
    individual_noise_sd: float,
) -> pd.DataFrame:
    cluster_ids = np.repeat(np.arange(n_clusters), rows_per_cluster)
    cluster_treatment = np.zeros(n_clusters, dtype=int)
    cluster_treatment[: n_clusters // 2] = 1
    rng.shuffle(cluster_treatment)
    treatment = np.repeat(cluster_treatment, rows_per_cluster)
    cluster_shock = rng.normal(0.0, cluster_shock_sd, size=n_clusters)
    outcome = (
        effect * treatment
        + np.repeat(cluster_shock, rows_per_cluster)
        + rng.normal(0.0, individual_noise_sd, size=len(cluster_ids))
    )
    return pd.DataFrame({"cluster": cluster_ids, "treatment": treatment, "outcome": outcome})


def run(
    replicates: int = 100,
    n_clusters: int = 200,
    rows_per_cluster: int = 4,
    seed: int = 20261227,
) -> dict[str, Any]:
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 20:
        raise ValueError("n_clusters must be an integer of at least 20")
    if n_clusters % 2:
        raise ValueError("n_clusters must be even for equal cluster assignment")
    if isinstance(rows_per_cluster, bool) or not isinstance(rows_per_cluster, int):
        raise ValueError("rows_per_cluster must be an integer of at least 2")
    if rows_per_cluster < 2:
        raise ValueError("rows_per_cluster must be an integer of at least 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    effect = 2.0
    cluster_shock_sd = 3.0
    individual_noise_sd = 0.5
    rows_by_method: dict[str, list[dict[str, Any]]] = {
        "iid_standard_error": [],
        "cluster_robust_standard_error": [],
    }
    for replicate in range(replicates):
        rng = np.random.default_rng([seed, replicate])
        data = _simulate(
            rng,
            n_clusters=n_clusters,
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
                    seed=seed + replicate,
                    cluster=cluster,
                )
                rows_by_method[method].append(
                    {
                        "estimate": estimate.estimate,
                        "se": estimate.se,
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
                        "se": None,
                        "truth": effect,
                        "covered": False,
                        "width": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    return {
        "protocol": {
            "seed": seed,
            "replicates": replicates,
            "clusters": n_clusters,
            "rows_per_cluster": rows_per_cluster,
            "sample_size": n_clusters * rows_per_cluster,
            "folds": 5,
            "true_average_treatment_effect": effect,
            "cluster_shock_sd": cluster_shock_sd,
            "individual_noise_sd": individual_noise_sd,
            "assignment": "complete randomization of half the clusters to each arm",
            "estimand": "row-weighted ATE; cluster sizes are equal",
            "limits": [
                "Synthetic randomized data only; no confounding or nuisance-model stress test.",
                "The iid method is intentionally misspecified because rows within clusters share shocks.",
                "The cluster method uses grouped cross-fitting and CR1 standard errors with a t reference.",
                "Results do not establish finite-sample coverage for few clusters, unequal cluster sizes, or observational studies.",
            ],
        },
        "results": {method: _summarize(rows) for method, rows in rows_by_method.items()},
    }


def _markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Clustered AIPW inference simulation",
        "",
        f"Seed `{protocol['seed']}`, `{protocol['replicates']}` replicates, "
        f"`{protocol['clusters']}` randomized clusters, and "
        f"`{protocol['rows_per_cluster']}` rows per cluster.",
        "",
        "The simulation assigns half the clusters to each treatment arm. Every row in a cluster "
        f"shares a random shock with SD `{protocol['cluster_shock_sd']}`. The true ATE is "
        f"`{protocol['true_average_treatment_effect']}`. Equal cluster sizes make the row-weighted "
        "and cluster-weighted effects equal. The comparison changes only the standard error and "
        "fold assignment. The iid method treats repeated rows as independent. The cluster method "
        "keeps each cluster in one cross-fitting fold and uses a CR1 standard error with a t "
        "reference distribution. Bias, RMSE, mean standard error, interval width, and CI coverage "
        "are conditional on successful fits. The successful-and-covered rate uses all attempts "
        "and is not standard CI coverage. Wilson 95% intervals show Monte Carlo uncertainty.",
        "",
        "| Inference | Success | Failures | Conditional CI coverage | Wilson 95% | Successful and covered (not standard CI coverage) | Bias | RMSE | Mean SE | Mean interval width |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in result["results"].items():
        interval = metrics["coverage_wilson_95"]
        coverage = metrics["coverage"]
        interval_text = f"{interval[0]:.3f}–{interval[1]:.3f}" if interval else "n/a"
        coverage_text = (
            f"{coverage:.3f} ({metrics['covered']}/{metrics['successful']})"
            if coverage is not None
            else "n/a"
        )
        usable_coverage = metrics["successful_and_covered_rate"]
        usable_coverage_text = f"{usable_coverage:.3f}" if usable_coverage is not None else "n/a"
        failure_rate = metrics["failure_rate"]
        failure_rate_text = f"{failure_rate:.3f}" if failure_rate is not None else "n/a"
        bias = f"{metrics['bias']:.3f}" if metrics["bias"] is not None else "n/a"
        rmse = f"{metrics['rmse']:.3f}" if metrics["rmse"] is not None else "n/a"
        mean_se = (
            f"{metrics['mean_standard_error']:.3f}"
            if metrics["mean_standard_error"] is not None
            else "n/a"
        )
        mean_width = (
            f"{metrics['mean_interval_width']:.3f}"
            if metrics["mean_interval_width"] is not None
            else "n/a"
        )
        lines.append(
            f"| {method} | {metrics['successful']}/{metrics['attempted_count']} | "
            f"{metrics['failure_count']}/{metrics['attempted_count']} "
            f"({failure_rate_text}) | {coverage_text} | {interval_text} | "
            f"{usable_coverage_text} | {bias} | {rmse} | {mean_se} | {mean_width} |"
        )
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {item}" for item in protocol["limits"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--clusters", type=int, default=200)
    parser.add_argument("--rows-per-cluster", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    result = run(args.replicates, args.clusters, args.rows_per_cluster, args.seed)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
