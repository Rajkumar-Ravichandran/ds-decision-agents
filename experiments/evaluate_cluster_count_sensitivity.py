"""Measure clustered AIPW interval coverage across independent-cluster counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.evaluate_clustered_aipw import run as run_clustered_aipw

DEFAULT_CLUSTER_COUNTS = (20, 40, 80, 200)


def run_grid(
    replicates: int = 250,
    cluster_counts: tuple[int, ...] = DEFAULT_CLUSTER_COUNTS,
    rows_per_cluster: int = 4,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Run the same clustered randomized design at several cluster counts."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if not isinstance(cluster_counts, tuple) or not cluster_counts:
        raise ValueError("cluster_counts must be a non-empty tuple")
    if any(
        isinstance(count, bool)
        or not isinstance(count, int)
        or count < 20
        or count % 2
        for count in cluster_counts
    ):
        raise ValueError("each cluster count must be an even integer of at least 20")
    if len(set(cluster_counts)) != len(cluster_counts):
        raise ValueError("cluster_counts must not contain duplicates")
    if isinstance(rows_per_cluster, bool) or not isinstance(rows_per_cluster, int):
        raise ValueError("rows_per_cluster must be an integer of at least 2")
    if rows_per_cluster < 2:
        raise ValueError("rows_per_cluster must be an integer of at least 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    scenarios = []
    for index, n_clusters in enumerate(cluster_counts):
        result = run_clustered_aipw(
            replicates=replicates,
            n_clusters=n_clusters,
            rows_per_cluster=rows_per_cluster,
            seed=seed + index * 1_000_003,
        )
        scenarios.append(result)
    return {
        "protocol": {
            "seed": seed,
            "replicates_per_cluster_count": replicates,
            "cluster_counts": list(cluster_counts),
            "rows_per_cluster": rows_per_cluster,
            "design": "same cluster-randomized, constant-effect design at each cluster count",
            "limits": [
                "Synthetic randomized data only; no confounding or nuisance-model stress test.",
                "Cluster sizes are equal, so row-weighted and cluster-weighted effects are equal.",
                "Each cluster count uses a separate deterministic seed stream.",
                "Monte Carlo coverage describes this design and does not validate other data-generating processes.",
            ],
        },
        "scenarios": scenarios,
    }


def markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Cluster-count sensitivity for clustered AIPW",
        "",
        f"{protocol['replicates_per_cluster_count']} replicates per cluster count; "
        f"{protocol['rows_per_cluster']} rows per cluster; seed `{protocol['seed']}`.",
        "",
        "The data-generating process and estimator settings stay fixed. Only the number of "
        "independent randomized clusters changes. The cluster method uses grouped cross-fitting, "
        "CR1 standard errors, and a t reference with cluster-count minus one degrees of freedom. "
        "The iid method is included as a misspecified reference because rows share a cluster shock.",
        "",
        "| Clusters | Method | Successful | Coverage | Wilson 95% | Mean interval width |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for scenario in result["scenarios"]:
        clusters = scenario["protocol"]["clusters"]
        for method, metrics in scenario["results"].items():
            ci = metrics["coverage_wilson_95"]
            ci_text = f"{ci[0]:.3f}–{ci[1]:.3f}" if ci else "n/a"
            coverage = metrics["coverage"]
            coverage_text = (
                f"{coverage:.3f} ({metrics['covered']}/{metrics['successful']})"
                if coverage is not None
                else "n/a"
            )
            width = metrics["mean_interval_width"]
            width_text = f"{width:.3f}" if width is not None else "n/a"
            lines.append(
                f"| {clusters} | {method} | {metrics['successful']}/{metrics['replicates']} | "
                f"{coverage_text} | {ci_text} | {width_text} |"
            )
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {limit}" for limit in protocol["limits"])
    lines.extend(
        [
            "- This is a coverage stress test, not evidence that CR1 with a t reference is valid "
            "for every small-cluster design.",
            "- It does not test unequal cluster sizes, cluster-level confounding, few treated "
            "clusters with severe imbalance, or alternative small-sample corrections.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=250)
    parser.add_argument("--clusters", type=int, nargs="+", default=list(DEFAULT_CLUSTER_COUNTS))
    parser.add_argument("--rows-per-cluster", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    result = run_grid(args.replicates, tuple(args.clusters), args.rows_per_cluster, args.seed)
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
