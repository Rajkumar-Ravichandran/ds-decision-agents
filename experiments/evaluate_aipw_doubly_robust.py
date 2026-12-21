"""Monte Carlo checks for AIPW under nuisance misspecification and poor overlap."""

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
    elif case == "poor_overlap_correct_nuisance_models":
        probability = 1 / (1 + np.exp(-(-0.2 + 3.0 * x)))
        effect = 2.5
        t = (rng.uniform(size=n) < probability).astype(int)
        y = effect * t + 1.4 * x + rng.normal(size=n)
    elif case == "poor_overlap_heterogeneous_effect_correct_nuisance_models":
        probability = 1 / (1 + np.exp(-(-0.2 + 3.0 * x)))
        effect = 2.0
        t = (rng.uniform(size=n) < probability).astype(int)
        y = 1.4 * x + t * (effect + 1.5 * x) + rng.normal(size=n)
    else:
        raise ValueError(f"Unknown simulation case: {case}")
    frame = pd.DataFrame({"t": t, "x": x, "y": y})
    if case == "poor_overlap_heterogeneous_effect_correct_nuisance_models":
        frame["true_effect"] = effect + 1.5 * x
    return frame, effect


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if row["error"] is None]
    covered = sum(row["covered"] for row in successful)
    errors = [row["estimate"] - row["truth"] for row in successful]
    clipped_shares = [
        row["share_clipped_propensity"]
        for row in successful
        if row["share_clipped_propensity"] is not None
    ]
    extreme_shares = [
        row["share_extreme_propensity"]
        for row in successful
        if row.get("share_extreme_propensity") is not None
    ]
    ess_treated = [row["ess_treated"] for row in successful if row.get("ess_treated") is not None]
    ess_control = [row["ess_control"] for row in successful if row.get("ess_control") is not None]
    max_weights = [row["max_weight"] for row in successful if row.get("max_weight") is not None]
    attempted = len(rows)
    success_count = len(successful)
    return {
        "replicates": attempted,
        "successful": success_count,
        "failures": attempted - success_count,
        "success_rate": success_count / attempted if attempted else None,
        "success_rate_wilson_95": _wilson(success_count, attempted),
        "covered": covered,
        "coverage": covered / success_count if successful else None,
        "coverage_wilson_95": _wilson(covered, success_count),
        "usable_coverage_rate": covered / attempted if attempted else None,
        "usable_coverage_wilson_95": _wilson(covered, attempted),
        "bias": float(np.mean(errors)) if errors else None,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "mean_share_clipped_propensity": (
            float(np.mean(clipped_shares)) if clipped_shares else None
        ),
        "mean_share_extreme_propensity": (
            float(np.mean(extreme_shares)) if extreme_shares else None
        ),
        "mean_ess_treated": float(np.mean(ess_treated)) if ess_treated else None,
        "mean_ess_control": float(np.mean(ess_control)) if ess_control else None,
        "mean_max_weight": float(np.mean(max_weights)) if max_weights else None,
    }


def run(replicates: int, n: int, seed: int) -> dict[str, Any]:
    if replicates < 1 or n < 100 or seed < 0:
        raise ValueError(
            "replicates must be positive, n must be at least 100, and seed non-negative"
        )
    cases = {
        "correct_outcome_misspecified_propensity": {},
        "correct_propensity_misspecified_outcome": {},
        "poor_overlap_correct_nuisance_models": {},
        "poor_overlap_heterogeneous_effect_correct_nuisance_models": {},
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
                    results[name].append(
                        {
                            "estimate": estimate.estimate,
                            "truth": truth,
                            "covered": estimate.ci_low <= truth <= estimate.ci_high,
                            "share_clipped_propensity": estimate.diagnostics.get(
                                "share_clipped_propensity"
                            ),
                            "share_extreme_propensity": estimate.diagnostics.get(
                                "share_extreme_propensity"
                            ),
                            "ess_treated": estimate.diagnostics.get("ess_treated"),
                            "ess_control": estimate.diagnostics.get("ess_control"),
                            "max_weight": estimate.diagnostics.get("max_weight"),
                            "error": None,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - retain estimator failure rates
                    results[name].append(
                        {
                            "estimate": None,
                            "truth": truth,
                            "covered": False,
                            "share_clipped_propensity": None,
                            "share_extreme_propensity": None,
                            "ess_treated": None,
                            "ess_control": None,
                            "max_weight": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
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
                "poor_overlap_correct_nuisance_models": (
                    "Treatment logit has a steep linear effect of x, which creates few observations "
                    "in one treatment arm at the covariate extremes. Both fitted nuisance models "
                    "are correctly specified and the treatment effect is constant. This is a finite-"
                    "sample overlap stress test, not a violation-proof identification design."
                ),
                "poor_overlap_heterogeneous_effect_correct_nuisance_models": (
                    "Treatment logit has a steep linear effect of x. The true effect is 2 + 1.5*x, "
                    "so the population average treatment effect is 2 for standard normal x. "
                    "Separate linear outcome models and the logistic propensity are correctly "
                    "specified. This finite-sample stress test does not establish reliable inference "
                    "when positivity fails."
                ),
            },
            "limits": [
                "Synthetic iid rows only; no unmeasured confounding.",
                "Both nuisance models are parametric and use one measured covariate.",
                "The poor-overlap case is a finite-sample stress test; it does not establish reliable "
                "inference when positivity fails.",
                "Does not test clustered data or LLM strategy selection.",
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
        "Two cases check AIPW when one nuisance model is correct and the other is misspecified. "
        "Two cases stress poor overlap with correctly specified nuisance models, one with a "
        "constant effect and one with a treatment effect that varies with x. "
        "Intervals use the estimator's normal approximation. Coverage is conditional on a "
        "successful estimate. Success rate includes every attempted replication. Usable coverage "
        "is the share of all attempts that produced an interval covering the truth. Wilson 95% "
        "intervals are reported for all three rates. Propensity, effective sample size, and weight "
        "diagnostics are reported where available.",
        "",
        "| Case | Estimator | Conditional coverage | Coverage Wilson 95% | Success rate | "
        "Success Wilson 95% | Usable coverage | Usable coverage Wilson 95% | Bias | RMSE | "
        "Mean clipped share | Mean extreme share | Mean treated ESS | Mean control ESS | "
        "Mean max weight |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case, models in result["results"].items():
        for method, metrics in models.items():
            coverage = metrics["coverage"]
            interval = metrics["coverage_wilson_95"]
            success = metrics["success_rate"]
            success_interval = metrics["success_rate_wilson_95"]
            usable_coverage = metrics["usable_coverage_rate"]
            usable_interval = metrics["usable_coverage_wilson_95"]
            if coverage is None or interval is None:
                coverage_text = coverage_interval_text = bias_text = rmse_text = "n/a"
            else:
                coverage_text = f"{coverage:.3f} ({metrics['covered']}/{metrics['successful']})"
                coverage_interval_text = f"{interval[0]:.3f}–{interval[1]:.3f}"
                bias_text = f"{metrics['bias']:.3f}"
                rmse_text = f"{metrics['rmse']:.3f}"
            success_text = f"{success:.3f}" if success is not None else "n/a"
            success_interval_text = (
                f"{success_interval[0]:.3f}–{success_interval[1]:.3f}"
                if success_interval is not None
                else "n/a"
            )
            usable_coverage_text = (
                f"{usable_coverage:.3f} ({metrics['covered']}/{metrics['replicates']})"
                if usable_coverage is not None
                else "n/a"
            )
            usable_interval_text = (
                f"{usable_interval[0]:.3f}–{usable_interval[1]:.3f}"
                if usable_interval is not None
                else "n/a"
            )
            clipped = metrics["mean_share_clipped_propensity"]
            clipped_text = f"{clipped:.3f}" if clipped is not None else "n/a"
            extreme = metrics["mean_share_extreme_propensity"]
            extreme_text = f"{extreme:.3f}" if extreme is not None else "n/a"
            ess_treated = metrics["mean_ess_treated"]
            ess_treated_text = f"{ess_treated:.1f}" if ess_treated is not None else "n/a"
            ess_control = metrics["mean_ess_control"]
            ess_control_text = f"{ess_control:.1f}" if ess_control is not None else "n/a"
            max_weight = metrics["mean_max_weight"]
            max_weight_text = f"{max_weight:.1f}" if max_weight is not None else "n/a"
            lines.append(
                f"| `{case}` | `{method}` | {coverage_text} | {coverage_interval_text} | "
                f"{success_text} ({metrics['successful']}/{metrics['replicates']}) | "
                f"{success_interval_text} | {usable_coverage_text} | {usable_interval_text} | "
                f"{bias_text} | {rmse_text} | {clipped_text} | {extreme_text} | "
                f"{ess_treated_text} | {ess_control_text} | {max_weight_text} |"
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
