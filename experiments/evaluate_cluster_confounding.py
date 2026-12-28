"""Measure clustered AIPW under observed confounding and nuisance misspecification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from dsal.causal.estimators import cross_fitted_aipw

SCENARIOS = {
    "both_nuisance_models_correct": {"propensity_quadratic": 0.0, "outcome_quadratic": 0.0},
    "propensity_model_correct": {"propensity_quadratic": 0.0, "outcome_quadratic": 0.35},
    "outcome_model_correct": {"propensity_quadratic": 0.15, "outcome_quadratic": 0.0},
    "both_nuisance_models_misspecified": {
        "propensity_quadratic": 0.15,
        "outcome_quadratic": 0.35,
    },
}


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if row["error"] is None]
    errors = [row["estimate"] - row["truth"] for row in successful]
    covered = sum(row["covered"] for row in successful)
    widths = [row["width"] for row in successful]
    count = len(successful)
    replicates = len(rows)
    if count:
        z = 1.959963984540054
        rate = covered / count
        denominator = 1 + z**2 / count
        center = (rate + z**2 / (2 * count)) / denominator
        radius = z * np.sqrt(rate * (1 - rate) / count + z**2 / (4 * count**2)) / denominator
        coverage_interval = [float(center - radius), float(center + radius)]
    else:
        coverage_interval = None
    bias = float(np.mean(errors)) if errors else None
    bias_mc_se = float(np.std(errors, ddof=1) / np.sqrt(count)) if count >= 2 else None
    return {
        "replicates": replicates,
        "successful": count,
        "failures": replicates - count,
        "success_rate": count / replicates,
        "covered": covered,
        "coverage": covered / count if count else None,
        "coverage_wilson_95": coverage_interval,
        "bias": bias,
        "bias_mc_se": bias_mc_se,
        "bias_mc_95": (
            [bias - 1.959963984540054 * bias_mc_se, bias + 1.959963984540054 * bias_mc_se]
            if bias is not None and bias_mc_se is not None
            else None
        ),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "mean_interval_width": float(np.mean(widths)) if widths else None,
    }


def _simulate(
    rng: np.random.Generator,
    *,
    n_clusters: int,
    rows_per_cluster: int,
    true_effect: float,
    propensity_quadratic: float,
    outcome_quadratic: float,
    cluster_shock_sd: float,
    individual_noise_sd: float,
) -> pd.DataFrame:
    z_cluster = rng.normal(size=n_clusters)
    treatment_probability = expit(
        0.65 * z_cluster + propensity_quadratic * (np.square(z_cluster) - 1.0)
    )
    treatment_cluster = rng.binomial(1, treatment_probability)
    cluster = np.repeat(np.arange(n_clusters), rows_per_cluster)
    z = np.repeat(z_cluster, rows_per_cluster)
    treatment = np.repeat(treatment_cluster, rows_per_cluster)
    cluster_shock = np.repeat(rng.normal(0.0, cluster_shock_sd, size=n_clusters), rows_per_cluster)
    outcome = (
        true_effect * treatment
        + 0.8 * z
        + outcome_quadratic * (np.square(z) - 1.0)
        + cluster_shock
        + rng.normal(0.0, individual_noise_sd, size=len(cluster))
    )
    return pd.DataFrame({"cluster": cluster, "treatment": treatment, "outcome": outcome, "z": z})


def run_grid(
    replicates: int = 500,
    n_clusters: int = 60,
    rows_per_cluster: int = 4,
    true_effect: float = 2.0,
    cluster_shock_sd: float = 1.5,
    individual_noise_sd: float = 0.8,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Compare omitted and adjusted observed confounding in four nuisance designs."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 20:
        raise ValueError("n_clusters must be an integer of at least 20")
    if (
        isinstance(rows_per_cluster, bool)
        or not isinstance(rows_per_cluster, int)
        or rows_per_cluster < 2
    ):
        raise ValueError("rows_per_cluster must be an integer of at least 2")
    numeric: dict[str, float] = {}
    for name, value in (
        ("true_effect", true_effect),
        ("cluster_shock_sd", cluster_shock_sd),
        ("individual_noise_sd", individual_noise_sd),
    ):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be finite")
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite") from exc
        if not np.isfinite(parsed):
            raise ValueError(f"{name} must be finite")
        numeric[name] = parsed
    if numeric["cluster_shock_sd"] < 0 or numeric["individual_noise_sd"] < 0:
        raise ValueError("noise standard deviations must be non-negative")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    scenarios = []
    for scenario_index, (scenario_name, design) in enumerate(SCENARIOS.items()):
        results: dict[str, list[dict[str, Any]]] = {
            "unadjusted_clustered_aipw": [],
            "z_adjusted_clustered_aipw": [],
        }
        propensity_values: list[np.ndarray] = []
        for replicate in range(replicates):
            scenario_seed = seed + scenario_index * 1_000_003
            rng = np.random.default_rng([scenario_seed, replicate])
            data = _simulate(
                rng,
                n_clusters=n_clusters,
                rows_per_cluster=rows_per_cluster,
                true_effect=numeric["true_effect"],
                propensity_quadratic=design["propensity_quadratic"],
                outcome_quadratic=design["outcome_quadratic"],
                cluster_shock_sd=numeric["cluster_shock_sd"],
                individual_noise_sd=numeric["individual_noise_sd"],
            )
            z_cluster = data.groupby("cluster", sort=False)["z"].first().to_numpy()
            propensity_values.append(
                expit(
                    0.65 * z_cluster + design["propensity_quadratic"] * (np.square(z_cluster) - 1.0)
                )
            )
            for method, covariates in (
                ("unadjusted_clustered_aipw", []),
                ("z_adjusted_clustered_aipw", ["z"]),
            ):
                try:
                    estimate = cross_fitted_aipw(
                        data,
                        treatment="treatment",
                        outcome="outcome",
                        covariates=covariates,
                        folds=2,
                        seed=scenario_seed + replicate,
                        cluster="cluster",
                    )
                    results[method].append(
                        {
                            "estimate": estimate.estimate,
                            "truth": numeric["true_effect"],
                            "covered": estimate.ci_low
                            <= numeric["true_effect"]
                            <= estimate.ci_high,
                            "width": estimate.ci_high - estimate.ci_low,
                            "error": None,
                        }
                    )
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    results[method].append(
                        {
                            "estimate": None,
                            "truth": numeric["true_effect"],
                            "covered": False,
                            "width": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        all_propensities = np.concatenate(propensity_values)
        quantiles = np.quantile(all_propensities, [0.05, 0.5, 0.95])
        scenarios.append(
            {
                "scenario": scenario_name,
                **design,
                "propensity_support": {
                    "p05": float(quantiles[0]),
                    "median": float(quantiles[1]),
                    "p95": float(quantiles[2]),
                    "share_below_005_or_above_095": float(
                        np.mean((all_propensities < 0.05) | (all_propensities > 0.95))
                    ),
                },
                "results": {method: _summarize(rows) for method, rows in results.items()},
            }
        )

    return {
        "schema_version": 1,
        "study": "clustered AIPW with observed confounding and nuisance misspecification",
        "protocol": {
            "seed": seed,
            "replicates_per_scenario": replicates,
            "n_clusters": n_clusters,
            "rows_per_cluster": rows_per_cluster,
            "folds": 2,
            "true_average_treatment_effect": numeric["true_effect"],
            "cluster_shock_sd": numeric["cluster_shock_sd"],
            "individual_noise_sd": numeric["individual_noise_sd"],
            "assignment": "Bernoulli cluster treatment with logit propensity depending on pre-treatment z",
            "outcome": "constant treatment effect plus pre-treatment z terms, cluster shock, and individual noise",
            "adjusted_model_covariate": "linear z only",
            "interval": "CR1 cluster-robust standard error with t reference and clusters minus one degrees of freedom",
            "estimand": "row-weighted average treatment effect; all clusters have equal size",
            "limits": [
                "Synthetic data only; no real customer or experiment data are used.",
                "The observed covariate z is the only treatment confounder; cluster shocks are independent of treatment conditional on z.",
                "The study tests a parametric linear nuisance model and one omitted quadratic term, not flexible machine-learning nuisance models.",
                "AIPW intervals use CR1 with a t reference; this study does not test CR2 or wild-cluster-bootstrap inference.",
                "Coverage is conditional on successful estimates and describes these simulation designs only.",
            ],
        },
        "scenarios": scenarios,
    }


def markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Clustered AIPW under observed confounding",
        "",
        f"{protocol['replicates_per_scenario']} replicates per design; seed `{protocol['seed']}`.",
        "",
        "Treatment is assigned at cluster level. The pre-treatment covariate `z` predicts both "
        "treatment and outcome. The adjusted estimator uses only linear `z`; scenario terms set "
        "whether that model is correct. The unadjusted estimator omits `z`. Both use grouped "
        "cross-fitting and CR1 cluster-robust intervals.",
        "",
        "Coverage shows the estimate and Wilson interval. Bias includes a normal-approximation "
        "95% Monte Carlo interval across independent simulation replicates.",
        "",
        "True propensity support is summarized over all simulated clusters in each design.",
        "",
        "| Nuisance design | Estimator | True propensity p05–p95 | Extreme share | Successful | Coverage (Wilson 95%) | Bias (MC 95%) | RMSE | Mean interval width |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario in result["scenarios"]:
        for method, metrics in scenario["results"].items():
            coverage = metrics["coverage"]
            coverage_text = (
                f"{coverage:.3f} ({metrics['covered']}/{metrics['successful']}; "
                f"{metrics['coverage_wilson_95'][0]:.3f}–"
                f"{metrics['coverage_wilson_95'][1]:.3f})"
                if coverage is not None
                else "n/a"
            )
            bias_interval = metrics["bias_mc_95"]
            bias = (
                f"{metrics['bias']:.3f} ({bias_interval[0]:.3f}–{bias_interval[1]:.3f})"
                if metrics["bias"] is not None and bias_interval is not None
                else "n/a"
            )
            rmse = f"{metrics['rmse']:.3f}" if metrics["rmse"] is not None else "n/a"
            width = (
                f"{metrics['mean_interval_width']:.3f}"
                if metrics["mean_interval_width"] is not None
                else "n/a"
            )
            support = scenario["propensity_support"]
            propensity_range = f"{support['p05']:.3f}–{support['p95']:.3f}"
            extreme_share = f"{support['share_below_005_or_above_095']:.3f}"
            lines.append(
                f"| {scenario['scenario']} | {method} | {propensity_range} | {extreme_share} | "
                f"{metrics['successful']}/{metrics['replicates']} | {coverage_text} | "
                f"{bias} | {rmse} | {width} |"
            )
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {item}" for item in protocol["limits"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--clusters", type=int, default=60)
    parser.add_argument("--rows-per-cluster", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    result = run_grid(
        replicates=args.replicates,
        n_clusters=args.clusters,
        rows_per_cluster=args.rows_per_cluster,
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
