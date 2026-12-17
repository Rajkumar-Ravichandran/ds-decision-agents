"""Monte Carlo check of AIPW when one nuisance model is misspecified."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dsal.causal.estimators import cross_fitted_aipw, ipw, regression_adjustment


def _wilson(successes: int, trials: int) -> list[float] | None:
    if trials == 0:
        return None
    z = 1.959963984540054
    rate = successes / trials
    denominator = 1 + z**2 / trials
    center = (rate + z**2 / (2 * trials)) / denominator
    radius = z * np.sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2)) / denominator
    return [float(center - radius), float(center + radius)]


def _simulate(case: str, rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, float]:
    x = rng.normal(size=n)
    if case == "correct_outcome_misspecified_propensity":
        probability = 1 / (1 + np.exp(-(-0.2 + 0.8 * x + 0.8 * x**2)))
        effect = 2.5
        t = (rng.uniform(size=n) < probability).astype(int)
        y = effect * t + 1.4 * x + rng.normal(size=n)
    elif case == "correct_propensity_misspecified_outcome":
        probability = 1 / (1 + np.exp(-(-0.2 + 0.7 * x)))
        effect = 4.0
        t = (rng.uniform(size=n) < probability).astype(int)
        y = effect * t + 1.5 * x + 3.0 * x**2 + rng.normal(size=n)
    else:
        raise ValueError(f"Unknown simulation case: {case}")
    return pd.DataFrame({"t": t, "x": x, "y": y}), effect


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if row["error"] is None]
    covered = sum(row["covered"] for row in successful)
    errors = [row["estimate"] - row["truth"] for row in successful]
    clipped_shares = [
        row["share_clipped_propensity"]
        for row in successful
        if row["share_clipped_propensity"] is not None
    ]
    return {
        "replicates": len(rows),
        "successful": len(successful),
        "failures": len(rows) - len(successful),
        "coverage": covered / len(successful) if successful else None,
        "coverage_wilson_95": _wilson(covered, len(successful)),
        "bias": float(np.mean(errors)) if errors else None,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "mean_share_clipped_propensity": (
            float(np.mean(clipped_shares)) if clipped_shares else None
        ),
    }


def run(replicates: int, n: int, seed: int) -> dict[str, Any]:
    if replicates < 1 or n < 100 or seed < 0:
        raise ValueError("replicates must be positive, n must be at least 100, and seed non-negative")
    cases = {
        "correct_outcome_misspecified_propensity": {},
        "correct_propensity_misspecified_outcome": {},
    }
    for case_index, case in enumerate(cases):
        results = {name: [] for name in ("cross_fitted_aipw", "ipw", "regression_adjustment")}
        for replicate in range(replicates):
            rng = np.random.default_rng([seed, case_index, replicate])
            frame, truth = _simulate(case, rng, n)
            for name, estimator in (
                ("cross_fitted_aipw", cross_fitted_aipw),
                ("ipw", ipw),
                ("regression_adjustment", regression_adjustment),
            ):
                try:
                    if name == "cross_fitted_aipw":
                        estimate = estimator(frame, "t", "y", ["x"], seed=seed + replicate)
                    else:
                        estimate = estimator(frame, "t", "y", ["x"])
                    results[name].append({
                        "estimate": estimate.estimate,
                        "truth": truth,
                        "covered": estimate.ci_low <= truth <= estimate.ci_high,
                        "share_clipped_propensity": estimate.diagnostics.get(
                            "share_clipped_propensity"
                        ),
                        "error": None,
                    })
                except Exception as exc:  # noqa: BLE001 - retain estimator failure rates
                    results[name].append({
                        "estimate": None,
                        "truth": truth,
                        "covered": False,
                        "share_clipped_propensity": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
        cases[case] = {name: _summarize(rows) for name, rows in results.items()}
    return {
        "protocol": {
            "seed": seed,
            "replicates_per_case": replicates,
            "sample_size": n,
            "covariates": ["x"],
            "cross_folds": 5,
            "cases": {
                "correct_outcome_misspecified_propensity": (
                    "Treatment logit depends on x and x squared; the fitted propensity uses x only. "
                    "Outcome is linear in x with a constant treatment effect."
                ),
                "correct_propensity_misspecified_outcome": (
                    "Treatment logit is linear in x; the fitted outcome uses x only, while the "
                    "true outcome also contains x squared."
                ),
            },
            "limits": [
                "Synthetic iid rows only; no unmeasured confounding.",
                "Both nuisance models are parametric and use one measured covariate.",
                "Does not test poor overlap, clustered data, or LLM strategy selection.",
            ],
        },
        "results": cases,
    }


def _markdown(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Cross-fitted AIPW doubly robust simulation",
        "",
        f"Protocol seed `{protocol['seed']}`, `{protocol['replicates_per_case']}` replicates "
        f"per case, and `{protocol['sample_size']}` rows per replicate.",
        "",
        "The cases check AIPW when one nuisance model is correct and the other is misspecified. "
        "Intervals use the estimator's normal approximation. Coverage intervals are Wilson 95% "
        "intervals over successful replications. Mean clipping is reported for AIPW.",
        "",
        "| Case | Estimator | Coverage | Wilson 95% interval | Bias | RMSE | Mean clipped share | Failures |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case, models in result["results"].items():
        for method, metrics in models.items():
            coverage = metrics["coverage"]
            interval = metrics["coverage_wilson_95"]
            if coverage is None or interval is None:
                coverage_text = interval_text = bias_text = rmse_text = "n/a"
            else:
                coverage_text = f"{coverage:.3f}"
                interval_text = f"{interval[0]:.3f}–{interval[1]:.3f}"
                bias_text = f"{metrics['bias']:.3f}"
                rmse_text = f"{metrics['rmse']:.3f}"
            clipped = metrics["mean_share_clipped_propensity"]
            clipped_text = f"{clipped:.3f}" if clipped is not None else "n/a"
            lines.append(
                f"| `{case}` | `{method}` | {coverage_text} | {interval_text} | "
                f"{bias_text} | {rmse_text} | {clipped_text} | {metrics['failures']} |"
            )
    lines.extend(["", "## Limits", ""])
    lines.extend(f"- {limit}" for limit in protocol["limits"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.replicates, args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "aipw-simulation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out / "aipw-simulation.md").write_text(_markdown(result), encoding="utf-8")
    print(_markdown(result))


if __name__ == "__main__":
    main()
