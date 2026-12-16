"""Run the experimentation agent over simulated scenarios, with traces and a summary.

Same run-directory layout as the analytics runner (ds-analytics-agent) (config.json, results.jsonl, events.jsonl,
summary.json). Scenarios are fixed by `scenario_seed`; `seeds` are model sampling seeds. The rules
baseline is scored on every scenario for comparison. model="rules" runs the baseline alone.
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from dsal.abtest.agent import AgentRun, rules_policy, run_agent, score_decision
from dsal.abtest.simulator import ScenarioSpec, build_scenario, make_specs
from dsal.llm import ChatModel, LiteLLMModel
from dsal.paths import DATA_HOME
from dsal.run_paths import RUN_FILES, run_directory, run_file, validate_run_name
from dsal.stats import item_bootstrap, wilson
from dsal.tracing import EventLog

RUNS_DIR = DATA_HOME / "runs"


def read_results(run_dir: Path) -> list[dict[str, Any]]:
    path = run_file(run_dir, "results.jsonl")
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _remove_crashed_results_for_resume(run_dir: Path) -> list[dict[str, Any]]:
    """Keep successful rows and make failed scenario/seed pairs eligible for a retry."""
    rows = read_results(run_dir)
    completed = [row for row in rows if row.get("stopped_reason") != "crash"]
    if len(completed) == len(rows):
        return rows

    path = run_file(run_dir, "results.jsonl")
    fd, temporary_name = tempfile.mkstemp(prefix=".results-", suffix=".jsonl", dir=run_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for row in completed:
                handle.write(json.dumps(row, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return completed


def run_abtest_eval(
    name: str,
    model: str | ChatModel = "rules",
    seeds: list[int] | None = None,
    workers: int = 4,
    n_scenarios: int = 45,
    scenario_seed: int = 0,
    temperature: float = 0.0,
    max_steps: int = 16,
    prompt_style: str = "guided",
    run_dir: Path | None = None,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    validate_run_name(name)
    if prompt_style not in ("guided", "unprescribed"):
        raise ValueError("prompt_style must be 'guided' or 'unprescribed'")
    if model == "rules" and prompt_style != "guided":
        raise ValueError("prompt_style comparisons require an LLM model")
    seeds = list(seeds) if seeds is not None else [0]
    is_rules = model == "rules"
    chat: ChatModel | None = None
    if not is_rules:
        chat = LiteLLMModel(model, temperature=temperature) if isinstance(model, str) else model
    model_name = "rules" if is_rules else chat.name  # type: ignore[union-attr]
    run_dir = Path(run_dir) if run_dir is not None else run_directory(RUNS_DIR, name)
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {filename: run_file(run_dir, filename) for filename in RUN_FILES}
    config = {
        "name": name,
        "kind": "abtest",
        "model": model_name,
        "seeds": seeds,
        "workers": workers,
        "n_scenarios": n_scenarios,
        "scenario_seed": scenario_seed,
        "temperature": temperature,
        "max_steps": max_steps,
        "prompt_style": prompt_style,
        "python_version": platform.python_version(),
        "litellm_version": version("litellm"),
        "model_revision": os.environ.get("DSAL_MODEL_REVISION"),
    }
    has_prior_events = artifact_paths["events.jsonl"].exists() and artifact_paths[
        "events.jsonl"
    ].stat().st_size > 0
    has_prior_results = artifact_paths["results.jsonl"].exists() and artifact_paths[
        "results.jsonl"
    ].stat().st_size > 0
    if has_prior_events or has_prior_results:
        try:
            previous_config = json.loads(artifact_paths["config.json"].read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("existing run artifacts have no valid config; use a new run name") from exc
        if previous_config != config:
            raise ValueError("run configuration differs from existing artifacts; use a new run name")
    artifact_paths["config.json"].write_text(json.dumps(config, indent=2))
    log = EventLog(artifact_paths["events.jsonl"])
    done = {
        (r["scenario_id"], r["seed"]) for r in _remove_crashed_results_for_resume(run_dir)
    }
    write_lock = threading.Lock()

    def task(spec: ScenarioSpec) -> list[dict[str, Any]]:
        sc = build_scenario(spec)
        t0 = time.perf_counter()
        rules = rules_policy(sc)
        rules_latency = round(time.perf_counter() - t0, 3)
        rules_score = score_decision(rules.final, sc.truth, rules.ok_steps)
        rows = []
        for seed in seeds:
            if (spec.id, seed) in done:
                continue
            emit = log.bind(scenario_id=spec.id, seed=seed)
            latency = rules_latency
            if is_rules:
                res: AgentRun = rules
                emit("final", step=len(rules.calls), arguments=rules.final)
            else:
                try:
                    res = run_agent(
                        chat,
                        sc,
                        seed=seed,
                        emit=emit,
                        max_steps=max_steps,
                        prompt_style=prompt_style,
                    )  # type: ignore[arg-type]
                    latency = res.episode.latency_s if res.episode else 0.0
                except Exception as e:
                    res = AgentRun(None, None, None, 0)
                    emit("crash", error=f"{type(e).__name__}: {e}"[:300])
            s = score_decision(res.final, sc.truth, res.ok_steps)
            ep = res.episode
            row = {
                "scenario_id": spec.id,
                "prompt_style": prompt_style,
                "family": sc.truth.family,
                "trap": sc.truth.trap,
                "seed": seed,
                "truth": sc.truth.decision,
                "acceptable": list(sc.truth.acceptable),
                **s,
                "primary_effect": (res.final or {}).get("primary_effect"),
                "true_effect_relative": sc.truth.true_effect_relative,
                "reasoning": str((res.final or {}).get("reasoning", ""))[:2000],
                "plan_frozen": res.plan_hash is not None,
                "plan_hash": res.plan_hash,
                "gate_refusals": res.gate_refusals,
                "tools_used": [c["tool"] for c in res.calls],
                "stopped_reason": ep.stopped_reason if ep else ("final" if res.final else "crash"),
                "n_steps": len(ep.steps) if ep else len(res.calls) + 1,
                "repairs": ep.repairs if ep else [],
                "latency_s": latency,
                "prompt_tokens": ep.prompt_tokens if ep else 0,
                "completion_tokens": ep.completion_tokens if ep else 0,
                "rules_decision": rules_score["decision"],
                "rules_correct": rules_score["correct"],
            }
            with write_lock, artifact_paths["results.jsonl"].open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            rows.append(row)
        return rows

    specs = [
        s
        for s in make_specs(n_scenarios, scenario_seed)
        if any((s.id, x) not in done for x in seeds)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, s) for s in specs]
        for fut in as_completed(futures):
            for row in fut.result():
                if on_result:
                    on_result(row)

    summary = summarize(read_results(run_dir))
    artifact_paths["summary.json"].write_text(json.dumps(summary, indent=2))
    return run_dir


def _rate(xs: list[bool]) -> float | None:
    return round(float(np.mean(xs)), 4) if xs else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_items": 0}
    by_item: dict[str, list[bool]] = defaultdict(list)
    rules_by_item: dict[str, bool] = {}
    for r in rows:
        by_item[r["scenario_id"]].append(bool(r["correct"]))
        rules_by_item[r["scenario_id"]] = bool(r["rules_correct"])
    items = {k: float(np.mean(v)) for k, v in by_item.items()}
    k, n = sum(bool(r["correct"]) for r in rows), len(rows)
    lo, hi = item_bootstrap(np.array(list(items.values())))
    seeds = sorted({r["seed"] for r in rows})
    non_ship = [r for r in rows if r["truth"] != "ship"]
    abstained = [r for r in rows if r["abstained"]]
    should = [r for r in rows if r["should_abstain"]]
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r)
    confusion: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        confusion[r["truth"]][r["decision"]] += 1
    total_tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)
    return {
        "n_items": len(items),
        "n_runs": n,
        "seeds": seeds,
        "accuracy": round(k / n, 4),
        "ci95_items": [round(lo, 4), round(hi, 4)],
        "wilson95_pooled": [round(x, 4) for x in wilson(k, n)],
        "exact_accuracy": _rate([r["exact"] for r in rows]),
        "accuracy_by_seed": {
            str(s): _rate([r["correct"] for r in rows if r["seed"] == s]) for s in seeds
        },
        "false_ship_rate": _rate([r["shipped"] for r in non_ship]),
        "false_ships": sum(r["false_ship"] for r in rows),
        "n_non_ship_runs": len(non_ship),
        "missed_ship_rate": _rate([not r["shipped"] for r in rows if r["truth"] == "ship"]),
        "abstention": {
            "n_abstained": len(abstained),
            "precision": _rate([r["should_abstain"] for r in abstained]),
            "recall": _rate([r["abstained"] for r in should]),
            "exact_on_should_abstain": _rate([r["exact"] for r in should]),
        },
        "accuracy_by_trap": {
            f: {"n": len(v), "accuracy": _rate([r["correct"] for r in v])}
            for f, v in sorted(by_family.items())
        },
        "confusion": {t: dict(c) for t, c in sorted(confusion.items())},
        "plan_frozen_rate": _rate([r["plan_frozen"] for r in rows]),
        "gate_refusals": sum(r["gate_refusals"] for r in rows),
        "mean_citation_validity": _rate([r["citation_validity"] for r in rows]),
        "stopped_reasons": dict(Counter(r["stopped_reason"] for r in rows)),
        "repairs": dict(Counter(x for r in rows for x in r["repairs"]).most_common()),
        "mean_steps": round(float(np.mean([r["n_steps"] for r in rows])), 2),
        "mean_latency_s": round(float(np.mean([r["latency_s"] for r in rows])), 2),
        "tokens_per_decision": round(total_tokens / n),
        "rules_baseline_accuracy": _rate(list(rules_by_item.values())),
        "rules_baseline_by_trap": {
            f: _rate([rules_by_item[i] for i in {r["scenario_id"] for r in v}])
            for f, v in sorted(by_family.items())
        },
    }
