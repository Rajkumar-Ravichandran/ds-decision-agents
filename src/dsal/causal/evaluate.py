"""Grade causal conclusions against the known structural truth and run parallel evaluations.

A run directory under DATA_HOME/runs/<name> holds config.json, results.jsonl (one line per
scenario and seed), events.jsonl (every model and tool call), and summary.json. Runs resume:
(scenario, seed) pairs already in results.jsonl are skipped.
"""

from __future__ import annotations

import json
import math
import threading
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dsal.artifacts import append_jsonl_result, atomic_write_text, read_jsonl_results
from dsal.calibration import binary_brier_loss, binary_log_loss, equal_width_ece
from dsal.causal.agent import BASELINES, CausalResult, Conclusion, run_baseline, run_causal_agent
from dsal.causal.simulator import (
    HARD_ADJUSTMENT_STRATEGIES,
    Scenario,
    Truth,
    generate_scenarios,
)
from dsal.llm import ChatModel, LiteLLMModel
from dsal.paths import DATA_HOME
from dsal.provenance import source_fingerprint
from dsal.run_paths import (
    RUN_FILES,
    run_directory,
    run_file,
    validate_resume_config,
    validate_run_name,
    validate_seeds,
)
from dsal.stats import item_bootstrap
from dsal.tracing import Emit, EventLog

RUNS_DIR = DATA_HOME / "runs"
STRATEGY_OK = ("ok", "missing_estimate", "ci_miss", "estimand_not_reported")


@dataclass
class CausalScore:
    failure: str
    correct: bool
    strategy_valid: bool
    abstained: bool
    should_abstain: bool
    covered: bool | None = None
    abs_bias: float | None = None
    grounded: bool | None = None
    citations_valid: bool = False
    effective_adjustment: list[str] | None = None


def _matches(value: float, reference: float) -> bool:
    """Tolerates the model rounding a tool's number to one decimal place."""
    return abs(value - reference) <= max(0.051, 0.005 * abs(reference))


def _grounding(c: Conclusion, results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The tool result the conclusion's estimate was copied from, preferring cited steps."""
    if c.estimate is None:
        return None
    candidates = [r for r in results if r.get("strategy") == c.strategy]
    cited = [r for r in candidates if r["step"] in c.cited_tool_steps]
    for r in [*reversed(cited), *reversed(candidates)]:
        if _matches(c.estimate, r["estimate"]):
            return r
    return None


def _same_subgroup(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a["column"] == b["column"] and float(a["value"]) == float(b["value"])


def _subgroup_estimand(estimand: str | None) -> bool:
    return bool(estimand) and "subgroup" in str(estimand).lower()


def score_conclusion(
    c: Conclusion | None, truth: Truth, results: list[dict[str, Any]]
) -> CausalScore:
    """Grade one conclusion. Checks run in order and the first failure is the label.

    Design checks read the grounded tool result (the one the estimate was copied from), not the
    conclusion's own claims. The hard-tier checks only fire when the truth sets the matching
    field, so standard-tier grading is unchanged:
    - invalid_instrument: truth.valid_instruments is set and the iv estimate did not come from
      one of them (or is not grounded).
    - wrong_population: the grounded estimate's subgroup differs from truth.required_subgroup
      (a restriction where none is wanted, or the wrong or missing one where one is).
    - wrong_window: truth.required_excluded_periods is set and the grounded did estimate kept
      one of those periods (or is not grounded).
    - estimand_not_reported: the truth is a subgroup estimand and the conclusion's estimand
      does not say subgroup. The free-text caveat itself is not graded.
    """
    should = not truth.identifiable
    if c is None or c.strategy is None:
        failure = "no_conclusion" if c is None else "unknown_strategy"
        return CausalScore(failure, False, False, False, should)
    abstained = c.strategy == "abstain"
    match = None if abstained else _grounding(c, results)
    covariate_strategies = (
        *HARD_ADJUSTMENT_STRATEGIES,
        *(("iv",) if truth.valid_instruments else ()),
    )
    adjustment = c.adjustment_set
    if match is not None and c.strategy in covariate_strategies:
        adjustment = match["covariates"]
    design = match or {}
    steps = {r["step"] for r in results}
    citations_valid = (
        bool(c.cited_tool_steps)
        and set(c.cited_tool_steps) <= steps
        and (abstained or (match is not None and match["step"] in c.cited_tool_steps))
    )
    has_ci = c.ci_low is not None and c.ci_high is not None
    covered = None
    if not abstained and has_ci:
        covered = min(c.ci_low, c.ci_high) <= truth.effect <= max(c.ci_low, c.ci_high)
    abs_bias = None if abstained or c.estimate is None else abs(c.estimate - truth.effect)

    if abstained:
        failure = "ok" if should else "unneeded_abstain"
    elif should:
        failure = "should_abstain"
    elif c.strategy not in truth.valid_strategies:
        failure = "wrong_strategy"
    elif (
        c.strategy == "iv"
        and truth.valid_instruments
        and design.get("instrument") not in truth.valid_instruments
    ):
        failure = "invalid_instrument"
    elif (match is not None or truth.required_subgroup is not None) and not _same_subgroup(
        design.get("subgroup"), truth.required_subgroup
    ):
        failure = "wrong_population"
    elif (
        c.strategy == "did"
        and truth.required_excluded_periods
        and not set(truth.required_excluded_periods) <= set(design.get("excluded_periods", []))
    ):
        failure = "wrong_window"
    elif c.strategy in covariate_strategies and set(truth.forbidden_adjustment) & set(adjustment):
        failure = "adjusted_post_treatment"
    elif c.strategy in covariate_strategies and not set(truth.required_adjustment) <= set(
        adjustment
    ):
        failure = "missing_confounder"
    elif c.estimate is None or not has_ci:
        failure = "missing_estimate"
    elif truth.estimand.endswith("_subgroup") and not _subgroup_estimand(c.estimand):
        failure = "estimand_not_reported"
    elif not covered:
        failure = "ci_miss"
    else:
        failure = "ok"
    return CausalScore(
        failure=failure,
        correct=failure == "ok",
        strategy_valid=failure in STRATEGY_OK,
        abstained=abstained,
        should_abstain=should,
        covered=covered,
        abs_bias=abs_bias,
        grounded=None if abstained else match is not None,
        citations_valid=citations_valid,
        effective_adjustment=list(adjustment),
    )


@dataclass
class CausalRunConfig:
    name: str
    model: str
    seeds: list[int]
    n_scenarios: int = 40
    scenario_seed: int = 0
    workers: int = 4
    max_steps: int = 12
    tier: str = "standard"
    temperature: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Runner = Callable[[Scenario, int, Emit], CausalResult]


def make_runner(model: ChatModel | str, max_steps: int = 12, temperature: float = 0.0) -> Runner:
    """`model` is a ChatModel, a LiteLLM model name, or "baseline:<policy>"."""
    if isinstance(model, str) and model.startswith("baseline:"):
        policy = model.split(":", 1)[1]
        if policy not in BASELINES:
            raise ValueError(f"Unknown baseline {policy!r}; choose from {BASELINES}")
        return lambda sc, seed, emit: run_baseline(sc, policy, emit=emit)
    chat = LiteLLMModel(model, temperature=temperature) if isinstance(model, str) else model
    return lambda sc, seed, emit: run_causal_agent(
        chat, sc, seed=seed, emit=emit, max_steps=max_steps
    )


def read_results(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl_results(run_file(run_dir, "results.jsonl"))


def result_row(sc: Scenario, seed: int, res: CausalResult) -> dict[str, Any]:
    s = score_conclusion(res.conclusion, sc.truth, res.tool_results)
    c = res.conclusion
    return {
        "item_id": sc.id,
        "family": sc.family,
        "tier": sc.tier,
        "seed": seed,
        **asdict(s),
        "strategy": c.strategy if c else None,
        "estimate": c.estimate if c else None,
        "ci_low": c.ci_low if c else None,
        "ci_high": c.ci_high if c else None,
        "identifiability_probability": c.identifiability_probability if c else None,
        "identifiability_probability_invalid": (
            c.identifiability_probability_invalid if c else False
        ),
        "adjustment_set": c.adjustment_set if c else [],
        "estimand": c.estimand if c else None,
        "cited_tool_steps": c.cited_tool_steps if c else [],
        "reasoning": (c.reasoning if c else "")[:2000],
        "truth": asdict(sc.truth),
        "tools_used": [st.tool for st in res.steps],
        "workflow_trace": [
            {"step": index, "tool": step.tool, "success": not step.error}
            for index, step in enumerate(res.steps)
        ],
        "stopped_reason": res.stopped_reason,
        "n_steps": len(res.steps),
        "n_tool_errors": sum(st.error for st in res.steps),
        "repairs": res.repairs,
        "latency_s": res.latency_s,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
    }


def run_causal_eval(
    name: str,
    model: ChatModel | str,
    seeds: list[int] | tuple[int, ...] = (0,),
    workers: int = 4,
    n_scenarios: int = 40,
    scenario_seed: int = 0,
    max_steps: int = 12,
    temperature: float = 0.0,
    runs_dir: Path | None = None,
    on_result: Callable[[dict[str, Any]], None] | None = None,
    tier: str = "standard",
) -> Path:
    """Run every (scenario, seed) pair of the tier ("standard", "hard" or "all")."""
    validate_run_name(name)
    seeds = validate_seeds(seeds)
    model_name = model if isinstance(model, str) else model.name
    cfg = CausalRunConfig(
        name,
        model_name,
        seeds,
        n_scenarios,
        scenario_seed,
        workers,
        max_steps,
        tier,
        temperature,
    )
    config = {**cfg.to_dict(), "source_fingerprint": source_fingerprint()}
    run_dir = run_directory(runs_dir or RUNS_DIR, name)
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {filename: run_file(run_dir, filename) for filename in RUN_FILES}
    validate_resume_config(
        artifact_paths["config.json"],
        artifact_paths["events.jsonl"],
        artifact_paths["results.jsonl"],
        config,
    )
    atomic_write_text(artifact_paths["config.json"], json.dumps(config, indent=2) + "\n")
    log = EventLog(artifact_paths["events.jsonl"])
    done = {(r["item_id"], r["seed"]) for r in read_results(run_dir)}
    write_lock = threading.Lock()
    runner = make_runner(model, max_steps, temperature)
    scenarios = generate_scenarios(n_scenarios, scenario_seed, tier)

    def task(sc: Scenario, seed: int) -> dict[str, Any]:
        emit = log.bind(item_id=sc.id, seed=seed)
        try:
            res = runner(sc, seed, emit)
        except Exception as e:
            res = CausalResult(sc.id, None, stopped_reason=f"crash: {e}"[:300])
        row = result_row(sc, seed, res)
        with write_lock:
            append_jsonl_result(artifact_paths["results.jsonl"], row)
        return row

    todo = [(sc, s) for sc in scenarios for s in cfg.seeds if (sc.id, s) not in done]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, sc, s) for sc, s in todo]
        for fut in as_completed(futures):
            row = fut.result()
            if on_result:
                on_result(row)

    summary = summarize(read_results(run_dir))
    atomic_write_text(artifact_paths["summary.json"], json.dumps(summary, indent=2) + "\n")
    return run_dir


def _metric(
    rows: list[dict[str, Any]],
    value: Callable[[dict[str, Any]], float],
    where: Callable[[dict[str, Any]], bool] = lambda r: True,
    digits: int = 4,
) -> dict[str, Any]:
    """Pooled mean over eligible rows with an item-bootstrap CI over per-item means."""
    eligible = [r for r in rows if where(r)]
    if not eligible:
        return {"n": 0, "value": None, "ci95_items": None}
    by_item: dict[str, list[float]] = defaultdict(list)
    for r in eligible:
        by_item[r["item_id"]].append(float(value(r)))
    lo, hi = item_bootstrap(np.array([np.mean(v) for v in by_item.values()]))
    return {
        "n": len(eligible),
        "value": round(float(np.mean([value(r) for r in eligible])), digits),
        "ci95_items": [round(lo, digits), round(hi, digits)],
    }


def _valid_identifiability_probability(row: dict[str, Any]) -> float | None:
    if row.get("identifiability_probability_invalid") is True:
        return None
    value = row.get("identifiability_probability")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    probability = float(value)
    return probability if math.isfinite(probability) and 0 <= probability <= 1 else None


def _invalid_identifiability_probability(row: dict[str, Any]) -> bool:
    if row.get("identifiability_probability_invalid") is True:
        return True
    value = row.get("identifiability_probability")
    if value is None:
        return False
    return _valid_identifiability_probability(row) is None


def _calibration_item_metric(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "value": None, "ci95_items": None}
    values = np.asarray([row[key] for row in rows], dtype=float)
    interval = item_bootstrap(values) if len(values) >= 2 else None
    return {
        "n": len(values),
        "value": round(float(values.mean()), 4),
        "ci95_items": [round(interval[0], 4), round(interval[1], 4)] if interval else None,
    }


def _identifiability_calibration(rows: list[dict[str, Any]], bins: int = 10) -> dict[str, Any]:
    """Summarize optional self-reported identifiability probabilities against simulator truth."""
    eligible = [r for r in rows if _valid_identifiability_probability(r) is not None]
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_item[row["item_id"]].append(row)
    item_rows: list[dict[str, Any]] = []
    for item_id, item in sorted(by_item.items()):
        labels = {int(not row["should_abstain"]) for row in item}
        if len(labels) != 1:
            raise ValueError(f"identifiability truth differs across runs for item {item_id!r}")
        item_rows.append(
            {
                "item_id": item_id,
                "identifiable": labels.pop(),
                "probability": float(
                    np.mean([_valid_identifiability_probability(row) for row in item])
                ),
                "brier": float(
                    np.mean(
                        [
                            binary_brier_loss(
                                _valid_identifiability_probability(row),
                                int(not row["should_abstain"]),
                            )
                            for row in item
                        ]
                    )
                ),
                "log_loss": float(
                    np.mean(
                        [
                            binary_log_loss(
                                _valid_identifiability_probability(row),
                                int(not row["should_abstain"]),
                            )
                            for row in item
                        ]
                    )
                ),
            }
        )
    ece, shared_bins = equal_width_ece(
        [item["probability"] for item in item_rows],
        [item["identifiable"] for item in item_rows],
        bins,
        include_empty=True,
    )
    reliability_bins = [
        {
            "lower": row["lower"],
            "upper": row["upper"],
            "n": row["count"],
            "mean_probability": row["confidence"],
            "observed_identifiable_rate": row["accuracy"],
        }
        for row in shared_bins
    ]

    return {
        "n_scored": len(eligible),
        "n_items": len(item_rows),
        "n_missing_probability": sum(
            r.get("identifiability_probability") is None
            and not _invalid_identifiability_probability(r)
            for r in rows
        ),
        "n_invalid_probability": sum(_invalid_identifiability_probability(r) for r in rows),
        "brier_score": _calibration_item_metric(item_rows, "brier"),
        "log_loss": _calibration_item_metric(item_rows, "log_loss"),
        "expected_calibration_error": round(ece, 4) if ece is not None else None,
        "reliability_bins": reliability_bins,
        "interpretation": (
            "Self-reported probability that the requested estimand is identifiable, scored against "
            "synthetic simulator truth. These metrics do not measure real-world causal validity."
        ),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_items": 0}
    n = len(rows)

    def identifiable_answer(r: dict[str, Any]) -> bool:
        return not r["abstained"] and not r["should_abstain"]

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r)
    total_tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)
    return {
        "n_items": len({r["item_id"] for r in rows}),
        "n_runs": n,
        "seeds": sorted({r["seed"] for r in rows}),
        "accuracy": _metric(rows, lambda r: r["correct"]),
        "strategy_valid_rate": _metric(rows, lambda r: r["strategy_valid"]),
        "abstention_precision": _metric(
            rows, lambda r: r["should_abstain"], lambda r: r["abstained"]
        ),
        "abstention_recall": _metric(rows, lambda r: r["abstained"], lambda r: r["should_abstain"]),
        "coverage": _metric(
            rows,
            lambda r: r["covered"],
            lambda r: identifiable_answer(r) and r["covered"] is not None,
        ),
        "mean_abs_bias": _metric(
            rows,
            lambda r: r["abs_bias"],
            lambda r: identifiable_answer(r) and r["abs_bias"] is not None,
            digits=3,
        ),
        "grounded_rate": _metric(
            rows, lambda r: r["grounded"], lambda r: r["grounded"] is not None
        ),
        "citations_valid_rate": _metric(rows, lambda r: r["citations_valid"]),
        "identifiability_calibration": _identifiability_calibration(rows),
        "by_family": {
            f: {
                "n": len(v),
                "accuracy": round(float(np.mean([r["correct"] for r in v])), 4),
                "strategy_valid": round(float(np.mean([r["strategy_valid"] for r in v])), 4),
                "abstained": round(float(np.mean([r["abstained"] for r in v])), 4),
            }
            for f, v in sorted(by_family.items())
        },
        "failures": dict(Counter(r["failure"] for r in rows).most_common()),
        "strategies": dict(Counter(str(r["strategy"]) for r in rows).most_common()),
        "stopped_reasons": dict(Counter(r["stopped_reason"].split(":")[0] for r in rows)),
        "runs_with_repairs": round(sum(bool(r["repairs"]) for r in rows) / n, 4),
        "mean_steps": round(float(np.mean([r["n_steps"] for r in rows])), 2),
        "mean_latency_s": round(float(np.mean([r["latency_s"] for r in rows])), 2),
        "tokens_per_question": round(total_tokens / n),
    }
