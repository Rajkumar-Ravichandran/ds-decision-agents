"""Score the investigation agent, or the deterministic baseline, against planted root causes.

The critic is a post-hoc pass, so every agent run is scored both before and after it on the same
episodes (a perfectly paired comparison); `critic` only picks which one is the primary score.
A run directory holds config.json, results.jsonl, events.jsonl, and summary.json, like
the analytics runner (ds-analytics-agent).
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dsal.artifacts import append_jsonl_result, atomic_write_text, read_jsonl_results
from dsal.llm import ChatModel, LiteLLMModel
from dsal.paths import DATA_HOME
from dsal.provenance import source_fingerprint
from dsal.rca.agent import RCAResult, baseline_report, investigate
from dsal.rca.baselines import multi_cause_report
from dsal.rca.scenarios import Scenario, Truth, build_scenarios
from dsal.run_paths import (
    RUN_FILES,
    run_directory,
    run_file,
    validate_resume_config,
    validate_run_name,
    validate_seeds,
)
from dsal.stats import item_bootstrap
from dsal.tracing import EventLog

RUNS_DIR = DATA_HOME / "runs"


@dataclass
class RCARunConfig:
    name: str
    model: str
    mode: str = "agent"
    critic: bool = True
    seeds: list[int] = field(default_factory=lambda: [0])
    n_scenarios: int = 40
    scenario_seed: int = 0
    workers: int = 4
    temperature: float = 0.0
    max_steps: int = 20


def _key(c: dict[str, Any]) -> tuple[str, str, str]:
    return (str(c["dimension"]).lower(), str(c["value"]).lower(), str(c["direction"]).lower())


def score_report(report: dict[str, Any] | None, truth: Truth) -> dict[str, Any]:
    """Root-cause matching on (dimension, value, direction), plus flag checks.

    A claim is a true positive if it matches any truth cause or one of its equivalents (a two-segment
    mix shift can be stated from either side). A missing report scores as wrong on every flag.
    """
    claims = (report or {}).get("root_causes", [])
    keys = list(dict.fromkeys(_key(c) for c in claims))
    truth_keys = [rc.keys() for rc in truth.root_causes]
    tp = sum(any(k in tk for tk in truth_keys) for k in keys)
    recalled = sum(any(k in tk for k in keys) for tk in truth_keys)
    mech_ok = sum(
        any(_key(c) in rc.keys() and c.get("mechanism") == rc.mechanism for c in claims)
        for rc in truth.root_causes
    )
    no_incident = (not truth.is_real_change or truth.is_expected) and not truth.is_data_issue
    if report is None:
        flags = {"is_real_change": False, "is_expected": False, "data_issue": False}
        false_incident = False if no_incident else None
    else:
        flags = {
            "is_real_change": report["is_real_change"] == truth.is_real_change,
            "is_expected": report["is_expected"] == truth.is_expected,
            "data_issue": report["data_issue"] == truth.is_data_issue,
        }
        incident = report["is_real_change"] and not report["is_expected"]
        false_incident = incident if no_incident else None
    flags_ok = all(flags.values())
    return {
        "tp": tp,
        "fp": len(keys) - tp,
        "fn": len(truth_keys) - recalled,
        "n_claims": len(keys),
        "n_truth": len(truth_keys),
        "mechanism_correct": mech_ok,
        "flags": flags,
        "flags_correct": flags_ok,
        "exact_match": flags_ok and tp == len(keys) and recalled == len(truth_keys),
        "false_incident": false_incident,
        "data_issue_flagged": report is not None and report["data_issue"],
        "failed": report is None,
    }


def read_results(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl_results(run_file(run_dir, "results.jsonl"))


def run_rca_eval(
    name: str,
    model: str | ChatModel = "ollama_chat/qwen3.5:9b",
    seeds: Iterable[int] = (0,),
    workers: int = 4,
    n_scenarios: int = 40,
    *,
    mode: str = "agent",
    critic: bool = True,
    temperature: float = 0.0,
    scenario_seed: int = 0,
    max_steps: int = 20,
    runs_dir: Path | None = None,
) -> Path:
    """Run `mode` ("agent", "baseline", or "baseline_multi") over the scenarios; resumable by
    (scenario, seed)."""
    if mode not in ("agent", "baseline", "baseline_multi"):
        raise ValueError("mode must be 'agent', 'baseline', or 'baseline_multi'")
    validate_run_name(name)
    seeds = validate_seeds(seeds)
    chat: ChatModel | None = None
    if mode == "agent":
        chat = LiteLLMModel(model, temperature=temperature) if isinstance(model, str) else model
    cfg = RCARunConfig(
        name=name,
        model=chat.name if chat else mode,
        mode=mode,
        critic=critic,
        seeds=seeds,
        n_scenarios=n_scenarios,
        scenario_seed=scenario_seed,
        workers=workers,
        temperature=temperature,
        max_steps=max_steps,
    )
    run_dir = run_directory(runs_dir or RUNS_DIR, name)
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {filename: run_file(run_dir, filename) for filename in RUN_FILES}
    config = {**asdict(cfg), "source_fingerprint": source_fingerprint()}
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
    scenarios = build_scenarios(n_scenarios, scenario_seed)

    def task(sc: Scenario, seed: int) -> dict[str, Any]:
        emit = log.bind(item_id=sc.id, seed=seed)
        t0 = time.perf_counter()
        if chat is None:
            report = multi_cause_report(sc) if mode == "baseline_multi" else baseline_report(sc)
            res = RCAResult(report, report)
            emit("final", arguments=report)
        else:
            try:
                res = investigate(chat, sc, max_steps=max_steps, seed=seed, emit=emit)
            except Exception as e:
                res = RCAResult(None, None)
                emit("crash", error=f"{type(e).__name__}: {e}"[:300])
        ep = res.episode
        primary = res.checked_report if critic else res.raw_report
        row = {
            "item_id": sc.id,
            "family": sc.family,
            "metric": sc.metric,
            "seed": seed,
            "truth": asdict(sc.truth),
            "description": sc.description,
            "report": primary,
            "raw_report": res.raw_report,
            "dropped": res.dropped,
            "score": score_report(primary, sc.truth),
            "score_raw": score_report(res.raw_report, sc.truth) if mode == "agent" else None,
            "stopped_reason": ep.stopped_reason if ep else ("final" if primary else "crash"),
            "n_steps": len(ep.steps) if ep else 0,
            "workflow_trace": [
                {"step": index, "tool": step.tool, "success": not step.error}
                for index, step in enumerate(ep.steps if ep else [])
            ],
            "repairs": ep.repairs if ep else [],
            "latency_s": ep.latency_s if ep else round(time.perf_counter() - t0, 3),
            "prompt_tokens": ep.prompt_tokens if ep else 0,
            "completion_tokens": ep.completion_tokens if ep else 0,
        }
        with write_lock:
            append_jsonl_result(artifact_paths["results.jsonl"], row)
        return row

    todo = [(sc, s) for sc in scenarios for s in cfg.seeds if (sc.id, s) not in done]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(task, sc, s) for sc, s in todo]):
            fut.result()

    summary = summarize(read_results(run_dir))
    atomic_write_text(artifact_paths["summary.json"], json.dumps(summary, indent=2) + "\n")
    return run_dir


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


def _ratio_ci(
    num: np.ndarray, den: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> list[float | None]:
    """Item bootstrap CI for a ratio of sums (micro precision or recall)."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if len(num) == 0 or den.sum() == 0:
        return [None, None]
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    d = den[idx].sum(axis=1)
    ratios = num[idx].sum(axis=1)[d > 0] / d[d > 0]
    return [_r(np.quantile(ratios, 0.025)), _r(np.quantile(ratios, 0.975))]


def _pr(scores: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(s["tp"] for s in scores)
    claims = sum(s["n_claims"] for s in scores)
    truth = sum(s["n_truth"] for s in scores)
    return {
        "precision": _r(tp / claims) if claims else None,
        "recall": _r((truth - sum(s["fn"] for s in scores)) / truth) if truth else None,
        "exact_match": _r(np.mean([s["exact_match"] for s in scores])) if scores else None,
        "flags_accuracy": _r(np.mean([s["flags_correct"] for s in scores])) if scores else None,
    }


def _block(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Micro P/R and exact match, with item-bootstrap CIs (seeds averaged within an item)."""
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_item[r["item_id"]].append(r[key])
    items = list(by_item.values())
    tp = np.array([np.mean([s["tp"] for s in v]) for v in items])
    claims = np.array([np.mean([s["n_claims"] for s in v]) for v in items])
    truth = np.array([np.mean([s["n_truth"] for s in v]) for v in items])
    found = np.array([np.mean([s["n_truth"] - s["fn"] for s in v]) for v in items])
    exact = np.array([np.mean([s["exact_match"] for s in v]) for v in items])
    out = _pr([r[key] for r in rows])
    out["precision_ci95"] = _ratio_ci(tp, claims)
    out["recall_ci95"] = _ratio_ci(found, truth)
    out["exact_match_ci95"] = [_r(x) for x in item_bootstrap(exact)]
    return out


def _rate(rows: list[dict[str, Any]], field_: str) -> dict[str, Any]:
    by_item: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["score"][field_] is not None:
            by_item[r["item_id"]].append(float(r["score"][field_]))
    if not by_item:
        return {"n": 0, "rate": None, "ci95": [None, None]}
    per_item = np.array([np.mean(v) for v in by_item.values()])
    n = sum(len(v) for v in by_item.values())
    rate = sum(sum(v) for v in by_item.values()) / n
    return {"n": n, "rate": _r(rate), "ci95": [_r(x) for x in item_bootstrap(per_item)]}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_items": 0}
    n = len(rows)
    families = sorted({r["family"] for r in rows})
    by_family = {
        f: {
            "n_runs": sum(r["family"] == f for r in rows),
            **_pr([r["score"] for r in rows if r["family"] == f]),
        }
        for f in families
    }
    recalled = sum(r["score"]["n_truth"] - r["score"]["fn"] for r in rows)
    mech = sum(r["score"]["mechanism_correct"] for r in rows)
    out: dict[str, Any] = {
        "n_items": len({r["item_id"] for r in rows}),
        "n_runs": n,
        "seeds": sorted({r["seed"] for r in rows}),
        **_block(rows, "score"),
        "mechanism_accuracy": _r(mech / recalled) if recalled else None,
        "by_family": by_family,
        "false_incident_rate": _rate(rows, "false_incident"),
        "false_incident_by_family": {
            f: _rate([r for r in rows if r["family"] == f], "false_incident")
            for f in ("noise_only", "expected_seasonality")
            if f in families
        },
        "data_issue_detection": _rate(
            [r for r in rows if r["family"] == "data_quality"], "data_issue_flagged"
        ),
        "data_issue_false_alarm": _rate(
            [r for r in rows if r["family"] != "data_quality"], "data_issue_flagged"
        ),
        "failed_runs": sum(r["score"]["failed"] for r in rows),
        "stopped_reasons": dict(Counter(r["stopped_reason"] for r in rows)),
        "repairs": dict(Counter(x for r in rows for x in r["repairs"]).most_common()),
        "mean_steps": _r(np.mean([r["n_steps"] for r in rows])),
        "mean_latency_s": _r(np.mean([r["latency_s"] for r in rows])),
        "tokens_per_run": round(sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / n),
    }
    if all(r.get("score_raw") for r in rows):
        out["critic"] = {
            "claims_raw": sum(r["score_raw"]["n_claims"] for r in rows),
            "claims_dropped": sum(len(r["dropped"]) for r in rows),
            "runs_with_drops": sum(bool(r["dropped"]) for r in rows),
            "drop_reasons": dict(Counter(d["reason"] for r in rows for d in r["dropped"])),
            "without_critic": _block(rows, "score_raw"),
        }
    return out
