"""Paired comparisons for A/B-agent prompt conditions."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from dsal.abtest.simulator import build_scenario, make_specs
from dsal.run_paths import run_file
from dsal.stats import paired_bootstrap_diff

COMPARABLE_CONFIG_KEYS = (
    "model",
    "source_fingerprint",
    "seeds",
    "n_scenarios",
    "scenario_seed",
    "temperature",
    "max_steps",
    "workers",
    "python_version",
    "litellm_version",
    "model_revision",
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _read_rows(path: Path, expected_style: str) -> dict[tuple[str, int], dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read results file {path}: {exc}") from exc

    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {path}, line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"expected an object in {path}, line {line_number}")
        if row.get("prompt_style") != expected_style:
            raise ValueError(
                f"{path}, line {line_number}: expected prompt_style {expected_style!r}"
            )
        scenario_id, seed = row.get("scenario_id"), row.get("seed")
        if not isinstance(scenario_id, str) or isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"{path}, line {line_number}: invalid scenario_id or seed")
        key = scenario_id, seed
        if key in rows:
            raise ValueError(f"duplicate scenario/seed result in {path}: {key}")
        required = (
            "truth",
            "decision",
            "acceptable",
            "correct",
            "false_ship",
            "family",
            "rules_correct",
            "plan_frozen",
            "gate_refusals",
            "citation_validity",
            "n_steps",
            "latency_s",
            "prompt_tokens",
            "completion_tokens",
            "stopped_reason",
        )
        for field in required:
            if field not in row:
                raise ValueError(f"{path}, line {line_number}: missing {field}")
        if (
            not isinstance(row["truth"], str)
            or not isinstance(row["decision"], str)
            or not isinstance(row["family"], str)
            or not isinstance(row["stopped_reason"], str)
        ):
            raise ValueError(
                f"{path}, line {line_number}: truth, decision, family, and stopped_reason must be strings"
            )
        if row["stopped_reason"] == "crash":
            raise ValueError(
                f"{path}, line {line_number}: model/tool crash makes this run invalid for comparison"
            )
        if (
            not isinstance(row["acceptable"], list)
            or not row["acceptable"]
            or any(not isinstance(value, str) for value in row["acceptable"])
        ):
            raise ValueError(
                f"{path}, line {line_number}: acceptable must be a non-empty string list"
            )
        for field in ("correct", "false_ship", "rules_correct", "plan_frozen"):
            if not isinstance(row[field], bool):
                raise ValueError(f"{path}, line {line_number}: {field} must be boolean")
        for field in ("gate_refusals", "n_steps", "prompt_tokens", "completion_tokens"):
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{path}, line {line_number}: {field} must be a non-negative integer"
                )
        for field in ("citation_validity", "latency_s"):
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{path}, line {line_number}: {field} must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"{path}, line {line_number}: {field} must be finite and non-negative"
                )
        if row["citation_validity"] > 1:
            raise ValueError(f"{path}, line {line_number}: citation_validity must be at most 1")
        rows[key] = row
    if not rows:
        raise ValueError(f"no results in {path}")
    return rows


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if isinstance(row.get(key), int | float)]
    return float(np.mean(values)) if values else None


def _rounded_diff(a: list[float], b: list[float], seed: int) -> dict[str, float]:
    result = paired_bootstrap_diff(np.asarray(a), np.asarray(b), seed=seed)
    return {key: round(result[key], 4) for key in ("diff", "lo", "hi")}


def _scenario_metric_difference(
    scenario_rows: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    metric: str,
    seed: int,
) -> dict[str, float]:
    """Compare a metric after averaging repeated model seeds within each scenario."""
    guided_values, unprescribed_values = [], []
    for pairs in scenario_rows.values():
        guided_scenario, unprescribed_scenario = [], []
        for guided, unprescribed in pairs:
            if metric == "total_tokens":
                guided_scenario.append(guided["prompt_tokens"] + guided["completion_tokens"])
                unprescribed_scenario.append(
                    unprescribed["prompt_tokens"] + unprescribed["completion_tokens"]
                )
            else:
                guided_scenario.append(guided[metric])
                unprescribed_scenario.append(unprescribed[metric])
        guided_values.append(float(np.mean(guided_scenario)))
        unprescribed_values.append(float(np.mean(unprescribed_scenario)))
    return _rounded_diff(guided_values, unprescribed_values, seed=seed)


def _validate_config(config: dict[str, Any], label: str) -> None:
    model = config.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError(f"{label} model name must be a non-empty string")
    fingerprint = config.get("source_fingerprint")
    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in fingerprint)
    ):
        raise ValueError(
            f"{label} source_fingerprint must be a 64-character lowercase SHA-256 digest"
        )
    for field in ("n_scenarios", "workers", "max_steps"):
        value = config.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} {field} must be a positive integer")
    scenario_seed = config.get("scenario_seed")
    if isinstance(scenario_seed, bool) or not isinstance(scenario_seed, int) or scenario_seed < 0:
        raise ValueError(f"{label} scenario_seed must be a non-negative integer")
    seeds = config.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds)
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError(f"{label} seeds must be a non-empty list of unique non-negative integers")
    temperature = config.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, int | float)
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError(f"{label} temperature must be finite and non-negative")


def compare_run_directories(guided_dir: Path, unprescribed_dir: Path) -> dict[str, Any]:
    """Compare two runs with matching model, design, and scenario-seed pairs."""
    guided_dir, unprescribed_dir = Path(guided_dir), Path(unprescribed_dir)
    guided_config = _read_json(run_file(guided_dir, "config.json"))
    unprescribed_config = _read_json(run_file(unprescribed_dir, "config.json"))
    _validate_config(guided_config, "guided run")
    _validate_config(unprescribed_config, "unprescribed run")
    if guided_config.get("prompt_style") != "guided":
        raise ValueError("guided run must use prompt_style='guided'")
    if unprescribed_config.get("prompt_style") != "unprescribed":
        raise ValueError("comparison run must use prompt_style='unprescribed'")
    if guided_config["model"] == "rules":
        raise ValueError("prompt-style comparison requires an LLM model")
    for key in COMPARABLE_CONFIG_KEYS:
        if guided_config.get(key) != unprescribed_config.get(key):
            raise ValueError(f"run configurations differ for {key}")

    guided = _read_rows(run_file(guided_dir, "results.jsonl"), "guided")
    unprescribed = _read_rows(run_file(unprescribed_dir, "results.jsonl"), "unprescribed")
    if guided.keys() != unprescribed.keys():
        missing = sorted(guided.keys() - unprescribed.keys())
        extra = sorted(unprescribed.keys() - guided.keys())
        raise ValueError(f"run results are not paired; missing={missing[:3]}, extra={extra[:3]}")
    configured_seeds = guided_config.get("seeds")
    observed_seeds = {seed for _, seed in guided}
    if not isinstance(configured_seeds, list) or set(configured_seeds) != observed_seeds:
        raise ValueError("run results do not match configured seeds")
    configured_scenarios = guided_config.get("n_scenarios")
    scenario_ids = {scenario_id for scenario_id, _ in guided}
    if isinstance(configured_scenarios, bool) or not isinstance(configured_scenarios, int):
        raise ValueError("configured scenario count must be an integer")
    if len(scenario_ids) != configured_scenarios:
        raise ValueError("run results do not match configured scenario count")
    if len(guided) != configured_scenarios * len(configured_seeds):
        raise ValueError("run results are incomplete for the configured scenarios and seeds")

    specs = make_specs(configured_scenarios, guided_config["scenario_seed"])
    expected = {spec.id: build_scenario(spec).truth for spec in specs}
    if scenario_ids != set(expected):
        raise ValueError("run scenario IDs do not match the configured simulator design")

    scenario_rows: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for key in sorted(guided):
        control, treatment = guided[key], unprescribed[key]
        truth = expected[key[0]]
        for row in (control, treatment):
            if (
                row["truth"] != truth.decision
                or row["family"] != truth.family
                or row["acceptable"] != list(truth.acceptable)
            ):
                raise ValueError(f"result does not match simulator truth at {key}")
            expected_correct = row["decision"] in row["acceptable"]
            expected_false_ship = row["decision"] == "ship" and row["truth"] != "ship"
            if row["correct"] != expected_correct or row["false_ship"] != expected_false_ship:
                raise ValueError(f"scored result fields are inconsistent at {key}")
        for field in ("truth", "family", "rules_correct"):
            if control.get(field) != treatment.get(field):
                raise ValueError(f"paired runs differ for {field} at {key}")
        scenario_rows[key[0]].append((control, treatment))

    guided_accuracy, unprescribed_accuracy = [], []
    guided_false_ship, unprescribed_false_ship = [], []
    by_family: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for pairs in scenario_rows.values():
        family = pairs[0][0]["family"]
        if any(control["family"] != family for control, _ in pairs):
            raise ValueError("one scenario ID maps to multiple trap families")
        by_family[family].extend(pairs)
        guided_accuracy.append(float(np.mean([control["correct"] for control, _ in pairs])))
        unprescribed_accuracy.append(
            float(np.mean([treatment["correct"] for _, treatment in pairs]))
        )
        if pairs[0][0]["truth"] != "ship":
            guided_false_ship.append(
                float(np.mean([control["false_ship"] for control, _ in pairs]))
            )
            unprescribed_false_ship.append(
                float(np.mean([treatment["false_ship"] for _, treatment in pairs]))
            )

    family_metrics = {}
    for family, pairs in sorted(by_family.items()):
        control_scores = [float(control["correct"]) for control, _ in pairs]
        treatment_scores = [float(treatment["correct"]) for _, treatment in pairs]
        family_metrics[family] = {
            "paired_runs": len(pairs),
            "guided_accuracy": round(float(np.mean(control_scores)), 4),
            "unprescribed_accuracy": round(float(np.mean(treatment_scores)), 4),
        }

    guided_rows = list(guided.values())
    unprescribed_rows = list(unprescribed.values())
    limits = [
        "This is a paired, single-model comparison on simulated A/B tests.",
        "The prompt ablation changes workflow-order guidance only. It does not test shell access or self-managed context.",
        "The scenario bootstrap interval does not establish equivalence or generalize to other models or real experiments.",
        "Latency is descriptive and depends on local machine load.",
    ]
    if not guided_config.get("model_revision"):
        limits.append("The run config does not pin the model revision.")
    if not guided_config.get("python_version") or not guided_config.get("litellm_version"):
        limits.append("The run config does not record all runtime versions.")

    return {
        "model": guided_config["model"],
        "model_revision": guided_config.get("model_revision"),
        "python_version": guided_config.get("python_version"),
        "litellm_version": guided_config.get("litellm_version"),
        "scenario_count": len(scenario_rows),
        "paired_decision_count": len(guided),
        "seeds": guided_config["seeds"],
        "primary_accuracy": {
            "guided": round(float(np.mean(guided_accuracy)), 4),
            "unprescribed": round(float(np.mean(unprescribed_accuracy)), 4),
            "difference_unprescribed_minus_guided": _rounded_diff(
                guided_accuracy, unprescribed_accuracy, seed=20261216
            ),
        },
        "false_ship_rate_nonship_cases": {
            "guided": round(float(np.mean(guided_false_ship)), 4) if guided_false_ship else None,
            "unprescribed": round(float(np.mean(unprescribed_false_ship)), 4)
            if unprescribed_false_ship
            else None,
            "difference_unprescribed_minus_guided": _rounded_diff(
                guided_false_ship, unprescribed_false_ship, seed=20261217
            )
            if guided_false_ship
            else None,
        },
        "by_trap_family": family_metrics,
        "safety_and_efficiency": {
            "guided_plan_frozen_rate": _mean(guided_rows, "plan_frozen"),
            "unprescribed_plan_frozen_rate": _mean(unprescribed_rows, "plan_frozen"),
            "guided_gate_refusals_per_decision": _mean(guided_rows, "gate_refusals"),
            "unprescribed_gate_refusals_per_decision": _mean(unprescribed_rows, "gate_refusals"),
            "guided_citation_validity": _mean(guided_rows, "citation_validity"),
            "unprescribed_citation_validity": _mean(unprescribed_rows, "citation_validity"),
            "guided_mean_steps": _mean(guided_rows, "n_steps"),
            "unprescribed_mean_steps": _mean(unprescribed_rows, "n_steps"),
            "guided_mean_latency_s": _mean(guided_rows, "latency_s"),
            "unprescribed_mean_latency_s": _mean(unprescribed_rows, "latency_s"),
            "guided_mean_total_tokens": _mean(
                [
                    {"tokens": row.get("prompt_tokens", 0) + row.get("completion_tokens", 0)}
                    for row in guided_rows
                ],
                "tokens",
            ),
            "unprescribed_mean_total_tokens": _mean(
                [
                    {"tokens": row.get("prompt_tokens", 0) + row.get("completion_tokens", 0)}
                    for row in unprescribed_rows
                ],
                "tokens",
            ),
            "paired_difference_unprescribed_minus_guided": {
                "bootstrap_unit": "scenario; model seeds averaged within each scenario",
                "plan_frozen_rate": _scenario_metric_difference(
                    scenario_rows, "plan_frozen", seed=20270101
                ),
                "gate_refusals_per_decision": _scenario_metric_difference(
                    scenario_rows, "gate_refusals", seed=20270102
                ),
                "citation_validity": _scenario_metric_difference(
                    scenario_rows, "citation_validity", seed=20270103
                ),
                "mean_steps": _scenario_metric_difference(scenario_rows, "n_steps", seed=20270104),
                "mean_latency_s": _scenario_metric_difference(
                    scenario_rows, "latency_s", seed=20270105
                ),
                "mean_total_tokens": _scenario_metric_difference(
                    scenario_rows, "total_tokens", seed=20270106
                ),
            },
        },
        "limits": limits,
    }
