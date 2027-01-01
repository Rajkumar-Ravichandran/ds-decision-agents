"""Compare residual-corrected standardization with an unadjusted cluster contrast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from dsal.causal.cluster_standardization import (
    _jackknife_variation_is_numerically_zero,
    cluster_standardized_mean_difference,
)


def _wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half_width = z * np.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return float(center - half_width), float(center + half_width)


def _raw_contrast(
    treatment: np.ndarray, outcome: np.ndarray, weights: np.ndarray
) -> float:
    return float(
        np.average(outcome[treatment == 1], weights=weights[treatment == 1])
        - np.average(outcome[treatment == 0], weights=weights[treatment == 0])
    )


def _jackknife_interval(
    treatment: np.ndarray,
    outcome: np.ndarray,
    weights: np.ndarray,
    confidence_level: float = 0.95,
) -> tuple[float, float | None, float | None]:
    estimates = np.array(
        [
            _raw_contrast(
                np.delete(treatment, index),
                np.delete(outcome, index),
                np.delete(weights, index),
            )
            for index in range(len(treatment))
        ]
    )
    center = float(estimates.mean())
    se = float(np.sqrt((len(estimates) - 1) / len(estimates) * np.square(estimates - center).sum()))
    critical = float(student_t.ppf((1 + confidence_level) / 2, len(estimates) - 1))
    estimate = _raw_contrast(treatment, outcome, weights)
    if _jackknife_variation_is_numerically_zero(estimate, estimates):
        return estimate, None, None
    return estimate, estimate - critical * se, estimate + critical * se


def _summarize(
    records: dict[str, list[dict[str, float | bool | None]]],
    estimation_failures: dict[str, int],
    inference_failures: dict[str, int],
) -> dict[str, dict[str, Any]]:
    summary = {}
    for name, rows in records.items():
        errors = np.array([row["estimate"] - row["truth"] for row in rows], dtype=float)
        interval_rows = [row for row in rows if row["covered"] is not None]
        covered = sum(bool(row["covered"]) for row in interval_rows)
        estimates = len(rows)
        intervals = len(interval_rows)
        summary[name] = {
            "successful_estimates": estimates,
            "estimation_failures": estimation_failures[name],
            "inference_successful": intervals,
            "inference_failures": inference_failures[name],
            "bias": float(errors.mean()) if estimates else None,
            "rmse": float(np.sqrt(np.mean(np.square(errors)))) if estimates else None,
            "coverage": covered / intervals if intervals else None,
            "coverage_wilson_95": _wilson_interval(covered, intervals),
            "mean_interval_width": (
                float(np.mean([row["width"] for row in interval_rows])) if intervals else None
            ),
        }
    return summary


def run(replicates: int = 200, clusters: int = 40, seed: int = 20261231) -> dict[str, Any]:
    """Run a finite-population simulation with unequal sizes and heterogeneous effects."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 20:
        raise ValueError("replicates must be an integer of at least 20")
    if isinstance(clusters, bool) or not isinstance(clusters, int) or clusters < 20:
        raise ValueError("clusters must be an integer of at least 20")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    profiles = ("balanced", "baseline_linked")
    records: dict[str, list[dict[str, float | bool | None]]] = {
        f"{profile}/{estimand}/{method}": []
        for profile in profiles
        for estimand in ("cluster_average", "individual_average")
        for method in ("unadjusted", "model_robust")
    }
    estimation_failures = {name: 0 for name in records}
    inference_failures = {name: 0 for name in records}
    for replicate in range(replicates):
        rng = np.random.default_rng([seed, replicate])
        baseline = rng.normal(size=clusters)
        size_probability = 1 / (1 + np.exp(-baseline))
        sizes = np.where(rng.random(clusters) < size_probability, 8, 2)
        baseline_mean = 2 + 2 * baseline + 1.5 * np.square(baseline)
        effect = 1 + 0.8 * baseline + 0.2 * sizes
        cluster_noise = rng.normal(0, 1.5, size=clusters)
        y0 = baseline_mean + cluster_noise
        y1 = y0 + effect
        assignment_probabilities = {
            "balanced": np.full(clusters, 0.5),
            "baseline_linked": np.where(baseline >= 0, 0.75, 0.25),
        }
        individual_noise = [rng.normal(0, 0.3, size=int(size)) for size in sizes]
        for profile_index, (profile, probabilities) in enumerate(assignment_probabilities.items()):
            assignment_rng = np.random.default_rng([seed, replicate, 100 + profile_index])
            treatment = assignment_rng.binomial(1, probabilities)
            observed_cluster_mean = np.where(treatment == 1, y1, y0)
            row_parts = []
            for index in range(clusters):
                row_parts.append(
                    pd.DataFrame(
                        {
                            "cluster": index,
                            "treatment": treatment[index],
                            "outcome": observed_cluster_mean[index] + individual_noise[index],
                            "baseline": baseline[index],
                            "target_size": sizes[index],
                            "probability": probabilities[index],
                        }
                    )
                )
            data = pd.concat(row_parts, ignore_index=True)

            for estimand, weights in (
                ("cluster_average", np.ones(clusters)),
                ("individual_average", sizes.astype(float)),
            ):
                truth = float(np.average(effect, weights=weights))
                key = f"{profile}/{estimand}/unadjusted"
                try:
                    estimate, lower, upper = _jackknife_interval(treatment, observed_cluster_mean, weights)
                    records[key].append(
                        {
                            "estimate": estimate,
                            "truth": truth,
                            "covered": None if lower is None or upper is None else lower <= truth <= upper,
                            "width": None if lower is None or upper is None else upper - lower,
                        }
                    )
                    if lower is None or upper is None:
                        inference_failures[key] += 1
                except (ValueError, ZeroDivisionError):
                    estimation_failures[key] += 1

                key = f"{profile}/{estimand}/model_robust"
                try:
                    result = cluster_standardized_mean_difference(
                        data,
                        "treatment",
                        "outcome",
                        "cluster",
                        "probability",
                        covariates=("baseline",),
                        estimand=estimand,
                        cluster_weight=("target_size" if estimand == "individual_average" else None),
                    )
                    if (
                        result.inference_status != "available"
                        or result.confidence_lower is None
                        or result.confidence_upper is None
                    ):
                        records[key].append(
                            {"estimate": result.estimate, "truth": truth, "covered": None, "width": None}
                        )
                        inference_failures[key] += 1
                    else:
                        records[key].append(
                            {
                                "estimate": result.estimate,
                                "truth": truth,
                                "covered": result.confidence_lower <= truth <= result.confidence_upper,
                                "width": result.confidence_upper - result.confidence_lower,
                            }
                        )
                except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
                    estimation_failures[key] += 1

    summary = _summarize(records, estimation_failures, inference_failures)
    return {
        "protocol": {
            "seed": seed,
            "replicates": replicates,
            "clusters": clusters,
            "assignment_profiles": {
                "balanced": "independent Bernoulli(0.5) at cluster level",
                "baseline_linked": "independent Bernoulli with known probability 0.75 when baseline >= 0 and 0.25 otherwise",
            },
            "cluster_sizes": "2 or 8, with probability of size 8 increasing with baseline",
            "cluster_size_timing": "fixed before assignment and supplied as the individual-average target weight",
            "baseline_mean": "2 + 2*x + 1.5*x^2 plus shared cluster noise",
            "treatment_effect": "1 + 0.8*x + 0.2*cluster_size",
            "working_model": "additive cluster-mean OLS on treatment and baseline; omits nonlinear baseline and treatment interaction",
            "truth": "finite-population average of the generated cluster effects, equally or size weighted",
            "limits": [
                "One synthetic data-generating process and two assignment profiles; not evidence for all assignment designs.",
                "The jackknife t interval is an approximation, not an exact finite-sample interval.",
                "Bias and RMSE use every successful point estimate. Coverage uses only valid intervals; estimation failures and degenerate inference are counted separately.",
            ],
        },
        "results": summary,
    }


def markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Model-robust cluster standardization simulation",
        "",
        f"{protocol['replicates']} replicates; {protocol['clusters']} clusters per replicate; seed `{protocol['seed']}`.",
        "",
        "The simulation links cluster size to a baseline variable and makes treatment effects vary with both baseline and size. It tests balanced assignment and a known probability that is higher for clusters with positive baseline. The working outcome model is additive and omits nonlinear and interaction terms. Both methods use delete-one-cluster jackknife t intervals. Point-estimate bias and RMSE include estimates with degenerate inference; coverage and interval width use valid intervals only. This is one controlled simulation, not broad validation.",
        "",
        "| Assignment | Estimand | Method | Estimates | Estimate failures | Valid intervals | Degenerate inference | Bias | RMSE | Coverage | Wilson 95% interval | Mean interval width |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["results"].items():
        profile, estimand, method = name.split("/")

        def fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3f}"

        interval = values["coverage_wilson_95"]
        interval_text = "n/a" if interval is None else f"{interval[0]:.3f}–{interval[1]:.3f}"
        lines.append(
            f"| {profile} | {estimand} | {method} | {values['successful_estimates']} | {values['estimation_failures']} | {values['inference_successful']} | {values['inference_failures']} | {fmt(values['bias'])} | {fmt(values['rmse'])} | {fmt(values['coverage'])} | {interval_text} | {fmt(values['mean_interval_width'])} |"
        )
    lines.extend(["", "## Protocol", ""])
    for key, value in protocol.items():
        if key == "limits":
            continue
        if key == "assignment_profiles":
            lines.append("- Assignment profiles:")
            lines.extend(f"  - {name}: {description}." for name, description in value.items())
            continue
        lines.append(f"- {key.replace('_', ' ').capitalize()}: {value}.")
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {limit}" for limit in protocol["limits"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--clusters", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.replicates, args.clusters, args.seed)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.markdown_out.write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
