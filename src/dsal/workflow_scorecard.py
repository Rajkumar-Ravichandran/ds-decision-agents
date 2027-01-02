"""Audit decision-agent workflow completion separately from statistical correctness."""

from __future__ import annotations

import html
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from dsal.artifacts import atomic_write_text
from dsal.stats import paired_bootstrap_diff

_MAX_CONFIG_BYTES = 1_000_000
_MAX_RESULTS_BYTES = 128 * 1024 * 1024
_DECISIONS = {"ship", "hold", "stop", "insufficient_evidence", "invalid_experiment"}
_CAUSAL_ESTIMATORS = {
    "difference_in_means": "naive_difference",
    "regression_adjustment": "regression_adjustment",
    "ipw": "ipw",
    "did": "did_estimate",
    "iv": "iv_estimate",
    "aipw": "aipw",
    "staggered_did": "staggered_did",
}


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _read_json(path: Path, limit: int) -> dict[str, Any]:
    try:
        with path.open("rb") as source:
            raw = source.read(limit + 1)
        if len(raw) > limit:
            raise ValueError(f"file exceeds the {limit}-byte limit: {path.name}")
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"cannot read valid JSON from {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path.name}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as source:
            raw = source.read(_MAX_RESULTS_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"cannot read results.jsonl: {exc}") from exc
    if len(raw) > _MAX_RESULTS_BYTES:
        raise ValueError(f"results file exceeds the {_MAX_RESULTS_BYTES}-byte limit")
    if raw and not raw.endswith(b"\n"):
        raise ValueError("results.jsonl has an incomplete final line; audit did not modify it")
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError("results.jsonl must use UTF-8") from exc
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(
                line,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (ValueError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"invalid JSON in results.jsonl line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"results.jsonl line {line_number} must be an object")
        rows.append(row)
    if not rows:
        raise ValueError("results.jsonl must contain at least one result")
    return rows


def _run_kind(config: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    if config.get("kind") == "abtest":
        kind = "abtest"
    elif all("strategy" in row and "citations_valid" in row for row in rows):
        kind = "causal"
    elif all("report" in row and isinstance(row.get("score"), dict) for row in rows):
        kind = "rca"
    else:
        raise ValueError("run artifacts do not match a supported A/B, RCA, or causal run")
    if not all(("scenario_id" in row if kind == "abtest" else "item_id" in row) for row in rows):
        raise ValueError(f"{kind} run has rows with missing task IDs")
    return kind


def _validate_trace(row: dict[str, Any], item: str) -> list[dict[str, Any]] | None:
    if "workflow_trace" not in row:
        return None
    value = row["workflow_trace"]
    if not isinstance(value, list):
        raise ValueError(f"workflow_trace must be a list in task {item}")
    output = []
    for index, step in enumerate(value):
        if not isinstance(step, dict):
            raise ValueError(f"workflow_trace step {index} must be an object in task {item}")
        number, tool, success = step.get("step"), step.get("tool"), step.get("success")
        if type(number) is not int or number < 0:
            raise ValueError(f"workflow_trace step number must be non-negative in task {item}")
        if not isinstance(tool, str) or not tool:
            raise ValueError(f"workflow_trace tool must be a non-empty string in task {item}")
        if not isinstance(success, bool):
            raise ValueError(f"workflow_trace success must be boolean in task {item}")
        output.append({"step": number, "tool": tool, "success": success})
    numbers = [step["step"] for step in output]
    if numbers != sorted(numbers) or len(numbers) != len(set(numbers)):
        raise ValueError(f"workflow_trace step numbers must be unique and ordered in task {item}")
    return output


def _stage(checks: dict[str, bool], name: str, value: bool) -> None:
    checks[name] = bool(value)


def _valid_fraction(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value) and 0 <= value <= 1
    except OverflowError:
        return False


def _workflow_checks(kind: str, row: dict[str, Any]) -> dict[str, bool] | None:
    item = str(row.get("scenario_id", row.get("item_id", "unknown")))
    trace = _validate_trace(row, item)
    if trace is None:
        return None
    successful = [step for step in trace if step["success"]]

    def positions(tool: str) -> list[int]:
        return [step["step"] for step in successful if step["tool"] == tool]

    def after(tool: str, prior: str) -> bool:
        a, b = positions(prior), positions(tool)
        return any(first < second for first in a for second in b)

    checks: dict[str, bool] = {}
    if kind == "abtest":
        freeze = positions("freeze_plan")
        _stage(
            checks,
            "preflight_before_preregistration",
            len(freeze) == 1
            and all(
                any(position < freeze[0] for position in positions(tool))
                for tool in ("check_srm", "power_analysis")
            )
            and type(row.get("gate_refusals")) is int
            and row["gate_refusals"] == 0,
        )
        _stage(
            checks,
            "preregistered_plan",
            row.get("plan_frozen") is True and len(freeze) == 1,
        )
        _stage(checks, "primary_analysis_after_plan", after("analyze_primary", "freeze_plan"))
        _stage(checks, "guardrails_after_plan", after("check_guardrails", "freeze_plan"))
        _stage(
            checks,
            "grounded_final_decision",
            row.get("stopped_reason") == "final"
            and isinstance(row.get("decision"), str)
            and row.get("decision") in _DECISIONS
            and type(row.get("n_cited")) is int
            and row["n_cited"] > 0
            and _valid_fraction(row.get("citation_validity"))
            and row.get("citation_validity") == 1.0,
        )
    elif kind == "rca":
        truth = row.get("truth")
        if not isinstance(truth, dict) or any(
            not isinstance(truth.get(key), bool)
            for key in ("is_real_change", "is_expected", "is_data_issue")
        ):
            raise ValueError(f"RCA truth flags must be present booleans in task {item}")
        test = positions("test_change")
        _stage(
            checks,
            "initial_change_test",
            bool(test)
            and bool(trace)
            and trace[0]["tool"] == "test_change"
            and trace[0]["success"],
        )
        completeness_required = bool(
            truth.get("is_real_change") or truth.get("is_expected") or truth.get("is_data_issue")
        )
        if completeness_required:
            _stage(checks, "data_completeness_check", after("check_completeness", "test_change"))
        event_context_required = bool(
            truth.get("is_expected")
            or (truth.get("is_real_change") and not truth.get("is_data_issue"))
        )
        if event_context_required:
            _stage(checks, "event_context_check", after("known_events", "check_completeness"))
        attribution_required = bool(
            truth.get("is_real_change")
            and not truth.get("is_expected")
            and not truth.get("is_data_issue")
        )
        if attribution_required:
            attribution = any(
                positions(tool) for tool in ("contributions", "decompose_rate", "drilldown")
            )
            _stage(
                checks,
                "cause_attribution_after_context",
                attribution
                and any(
                    after(tool, "known_events")
                    for tool in ("contributions", "decompose_rate", "drilldown")
                ),
            )
        report = row.get("report")
        _stage(
            checks,
            "final_investigation_report",
            row.get("stopped_reason") == "final" and isinstance(report, dict),
        )
    else:
        strategy = row.get("strategy")
        _stage(
            checks,
            "data_description_first",
            bool(trace) and trace[0]["tool"] == "describe_data" and trace[0]["success"],
        )
        if strategy == "abstain":
            evidence = bool(row.get("cited_tool_steps")) and row.get("citations_valid") is True
        else:
            estimator = _CAUSAL_ESTIMATORS.get(strategy) if isinstance(strategy, str) else None
            evidence = bool(estimator and positions(estimator))
        _stage(checks, "design_evidence_or_estimate", evidence)
        _stage(
            checks,
            "grounded_conclusion",
            row.get("stopped_reason") == "final"
            and isinstance(strategy, str)
            and bool(strategy)
            and row.get("citations_valid") is True
            and (strategy == "abstain" or row.get("grounded") is True),
        )
    return checks


def _decision_correct(kind: str, row: dict[str, Any]) -> bool:
    if kind == "abtest":
        value = row.get("correct")
    elif kind == "causal":
        value = row.get("correct")
    else:
        score = row.get("score")
        value = score.get("exact_match") if isinstance(score, dict) else None
    if not isinstance(value, bool):
        raise ValueError(
            f"decision score is missing or invalid in task {row.get('item_id', row.get('scenario_id'))}"
        )
    return value


def _rounded_rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else round(numerator / denominator, 4)


def _evaluate_run(run_dir: str | Path, *, include_task_outcomes: bool = False) -> dict[str, Any]:
    root = Path(run_dir).expanduser()
    config = _read_json(root / "config.json", _MAX_CONFIG_BYTES)
    rows = _read_jsonl(root / "results.jsonl")
    kind = _run_kind(config, rows)
    seeds = config.get("seeds")
    n_scenarios = config.get("n_scenarios")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(seeds) != len(set(seeds))
        or type(n_scenarios) is not int
        or n_scenarios < 1
    ):
        raise ValueError(
            "run config must contain positive n_scenarios and unique non-negative seeds"
        )
    if n_scenarios > 100_000 or len(seeds) > 1_000:
        raise ValueError("run config exceeds the workflow scorecard's 100,000-task limit")
    scenario_seed = config.get("scenario_seed", 0)
    if type(scenario_seed) is not int or scenario_seed < 0:
        raise ValueError("run config scenario_seed must be a non-negative integer")
    fingerprint = config.get("source_fingerprint")
    if fingerprint is not None and (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in fingerprint)
    ):
        raise ValueError("run config source_fingerprint must be a lowercase SHA-256 digest")
    expected = n_scenarios * len(seeds)
    if len(rows) > expected:
        raise ValueError("results.jsonl contains more rows than the run config allows")
    identity_key = "scenario_id" if kind == "abtest" else "item_id"
    seen: set[tuple[str, int]] = set()
    traced = complete = correct = end_to_end = 0
    stage_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_family: dict[str, list[tuple[bool | None, bool]]] = defaultdict(list)
    task_outcomes: list[dict[str, Any]] = []
    for row in rows:
        item, seed = row.get(identity_key), row.get("seed")
        if not isinstance(item, str) or type(seed) is not int or seed not in seeds:
            raise ValueError("result rows must contain a task ID and a configured seed")
        key = item, seed
        if key[0].strip() == "":
            raise ValueError("result task IDs must not be blank")
        if key in seen:
            raise ValueError(f"duplicate result for task and seed: {item}, {seed}")
        seen.add(key)
        is_correct = _decision_correct(kind, row)
        checks = _workflow_checks(kind, row)
        workflow_complete = None if checks is None else all(checks.values())
        correct += is_correct
        if checks is not None:
            traced += 1
            complete += workflow_complete is True
            end_to_end += workflow_complete is True and is_correct
            for stage, passed in checks.items():
                stage_totals[stage][0] += int(passed)
                stage_totals[stage][1] += 1
        family = row.get("family", row.get("tier", "unspecified"))
        if not isinstance(family, str):
            family = "unspecified"
        by_family[family].append((workflow_complete, is_correct))
        if include_task_outcomes:
            task_outcomes.append(
                {
                    "task_id": item,
                    "seed": seed,
                    "family": family,
                    "truth": row.get("truth"),
                    "workflow_complete": workflow_complete,
                    "decision_correct": is_correct,
                    "end_to_end_success": (
                        None if workflow_complete is None else workflow_complete and is_correct
                    ),
                    "stages": checks,
                }
            )

    family_report = {}
    for family, values in sorted(by_family.items()):
        family_traced = sum(workflow is not None for workflow, _ in values)
        family_complete = sum(workflow is True for workflow, _ in values)
        family_report[family] = {
            "observed_runs": len(values),
            "workflow_trace_runs": family_traced,
            "workflow_completion_rate": _rounded_rate(family_complete, family_traced),
            "decision_grader_pass_rate": _rounded_rate(sum(ok for _, ok in values), len(values)),
            "end_to_end_success_rate": _rounded_rate(
                sum(workflow is True and ok for workflow, ok in values), family_traced
            ),
        }
    result = {
        "run_name": config.get("name", root.name),
        "agent": kind,
        "model": config.get("model", "unknown"),
        "design": {
            "n_scenarios": n_scenarios,
            "scenario_seed": scenario_seed,
            "seeds": seeds,
            "source_fingerprint": fingerprint,
            "tier": config.get("tier"),
            "prompt_style": config.get("prompt_style"),
        },
        "expected_runs": expected,
        "observed_runs": len(rows),
        "missing_runs": expected - len(rows),
        "artifact_coverage_rate": _rounded_rate(len(rows), expected),
        "workflow_trace_runs": traced,
        "workflow_trace_coverage_rate": _rounded_rate(traced, expected),
        "workflow_completion_rate": _rounded_rate(complete, traced),
        "workflow_stages": {
            name: {"passed": counts[0], "required": counts[1], "pass_rate": _rounded_rate(*counts)}
            for name, counts in sorted(stage_totals.items())
        },
        "decision_grader_pass_rate": _rounded_rate(correct, len(rows)),
        "end_to_end_success_rate": _rounded_rate(end_to_end, traced),
        "status": "complete" if len(rows) == expected else "incomplete",
        "workflow_evidence_status": (
            "complete" if traced == expected else "partial" if traced else "unavailable"
        ),
        "by_family": family_report,
    }
    if include_task_outcomes:
        result["_task_outcomes"] = task_outcomes
    return result


def evaluate_workflow_scorecard(run_dirs: list[str | Path]) -> dict[str, Any]:
    """Score end-to-end completion and decision quality for one or more local runs."""
    if not run_dirs:
        raise ValueError("provide at least one run directory")
    roots = [Path(path).expanduser().resolve(strict=False) for path in run_dirs]
    if len(roots) != len(set(roots)):
        raise ValueError("provide each run directory only once")
    runs = [_evaluate_run(path) for path in run_dirs]
    return {
        "schema_version": 1,
        "metric_definitions": {
            "workflow_completion_rate": (
                "Share of runs with a recorded workflow trace that pass every required stage. "
                "Legacy runs without workflow_trace are not scored for completion."
            ),
            "decision_grader_pass_rate": (
                "Share of observed runs that pass the existing simulator decision grader. RCA uses exact report match; A/B and causal use their documented acceptable outcomes."
            ),
            "end_to_end_success_rate": (
                "Share of runs with a workflow trace that pass both workflow stages and the "
                "existing decision grader."
            ),
        },
        "scope": (
            "Local tool-agent workflows over the project's deterministic simulators. This report "
            "does not test desktop control, notebooks, browsers, external data retrieval, or real "
            "business outcomes. It audits saved run artifacts and does not modify them."
        ),
        "runs": runs,
    }


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _paired_task_rates(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    metric: str,
    *,
    bootstrap_replicates: int,
    bootstrap_seed: int,
    stage: str | None = None,
) -> dict[str, Any]:
    def grouped(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
        values: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            outcome = row["stages"].get(stage) if stage else row[metric]
            if outcome is not None:
                values[row["task_id"]].append(float(outcome))
        return values

    baseline = grouped(baseline_rows)
    candidate = grouped(candidate_rows)
    if baseline.keys() != candidate.keys():
        raise ValueError("baseline and candidate stage applicability differs")
    task_ids = sorted(baseline)
    if not task_ids:
        raise ValueError("paired comparison has no applicable task clusters")
    if any(len(baseline[item]) != len(candidate[item]) for item in task_ids):
        raise ValueError("baseline and candidate seed counts differ within a task")
    baseline_rates = np.asarray([np.mean(baseline[item]) for item in task_ids], dtype=float)
    candidate_rates = np.asarray([np.mean(candidate[item]) for item in task_ids], dtype=float)
    if len(task_ids) < 2:
        if stage is None:
            raise ValueError("paired bootstrap needs at least two task clusters")
        return {
            "task_clusters": 1,
            "paired_task_seed_rows": len(baseline[task_ids[0]]),
            "baseline_rate": round(float(baseline_rates.mean()), 4),
            "candidate_rate": round(float(candidate_rates.mean()), 4),
            "difference_percentage_points": round(
                float(candidate_rates.mean() - baseline_rates.mean()) * 100, 2
            ),
            "interval_95_percentage_points": None,
            "bootstrap_share_nonpositive": None,
            "uncertainty_status": "not_available_fewer_than_two_task_clusters",
            "uncertainty_warning": "fewer than two applicable task clusters",
        }
    result = paired_bootstrap_diff(
        baseline_rates,
        candidate_rates,
        n_boot=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    return {
        "task_clusters": len(task_ids),
        "paired_task_seed_rows": sum(len(baseline[item]) for item in task_ids),
        "baseline_rate": round(float(baseline_rates.mean()), 4),
        "candidate_rate": round(float(candidate_rates.mean()), 4),
        "difference_percentage_points": round(result["diff"] * 100, 2),
        "interval_95_percentage_points": [
            round(result["lo"] * 100, 2),
            round(result["hi"] * 100, 2),
        ],
        "bootstrap_share_nonpositive": round(result["p_not_better"], 4),
        "uncertainty_status": "estimated",
        "uncertainty_warning": (
            "fewer than ten task clusters; interval is unstable" if len(task_ids) < 10 else None
        ),
    }


def compare_workflow_runs(
    baseline_dir: str | Path,
    candidate_dir: str | Path,
    *,
    bootstrap_replicates: int = 5000,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    """Compare complete, design-matched saved runs with paired task-cluster bootstrap."""
    if isinstance(bootstrap_replicates, bool) or not isinstance(bootstrap_replicates, int):
        raise ValueError("bootstrap_replicates must be an integer from 100 to 20000")
    if not 100 <= bootstrap_replicates <= 20_000:
        raise ValueError("bootstrap_replicates must be an integer from 100 to 20000")
    if (
        isinstance(bootstrap_seed, bool)
        or not isinstance(bootstrap_seed, int)
        or bootstrap_seed < 0
    ):
        raise ValueError("bootstrap_seed must be a non-negative integer")
    baseline_root = Path(baseline_dir).expanduser().resolve(strict=False)
    candidate_root = Path(candidate_dir).expanduser().resolve(strict=False)
    if baseline_root == candidate_root:
        raise ValueError("baseline and candidate must be different run directories")
    baseline = _evaluate_run(baseline_dir, include_task_outcomes=True)
    candidate = _evaluate_run(candidate_dir, include_task_outcomes=True)
    baseline_rows = baseline.pop("_task_outcomes")
    candidate_rows = candidate.pop("_task_outcomes")
    if baseline["agent"] != candidate["agent"]:
        raise ValueError("baseline and candidate must use the same agent workflow")
    for label, run in (("baseline", baseline), ("candidate", candidate)):
        if run["status"] != "complete":
            raise ValueError(
                f"{label} run is incomplete; paired comparison needs every configured row"
            )
        if run["workflow_evidence_status"] != "complete":
            raise ValueError(f"{label} run has missing workflow traces")
        if not run["design"]["source_fingerprint"]:
            raise ValueError(f"{label} run has no source fingerprint for design verification")
    if baseline["design"]["source_fingerprint"] != candidate["design"]["source_fingerprint"]:
        raise ValueError("baseline and candidate source fingerprints differ")
    for key in ("n_scenarios", "scenario_seed", "tier"):
        if baseline["design"][key] != candidate["design"][key]:
            raise ValueError(f"baseline and candidate design field {key} differs")
    if sorted(baseline["design"]["seeds"]) != sorted(candidate["design"]["seeds"]):
        raise ValueError("baseline and candidate model seeds differ")
    if baseline["design"]["n_scenarios"] < 2:
        raise ValueError("paired comparison needs at least two configured task clusters")

    def keyed(rows: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
        result = {(row["task_id"], row["seed"]): row for row in rows}
        if len(result) != len(rows):
            raise ValueError("run has duplicate task and seed outcomes")
        return result

    baseline_by_key, candidate_by_key = keyed(baseline_rows), keyed(candidate_rows)
    if baseline_by_key.keys() != candidate_by_key.keys():
        raise ValueError("baseline and candidate task/seed pairs differ")
    if len({task for task, _ in baseline_by_key}) != baseline["design"]["n_scenarios"]:
        raise ValueError("observed task count does not match the configured scenario count")
    for key, before in baseline_by_key.items():
        after = candidate_by_key[key]
        if before["truth"] is None or after["truth"] is None:
            raise ValueError(f"baseline and candidate need simulator truth for task {key[0]}")
        if before["family"] != after["family"] or _canonical(before["truth"]) != _canonical(
            after["truth"]
        ):
            raise ValueError(f"baseline and candidate task truth differs for {key[0]}")
        if before["stages"].keys() != after["stages"].keys():
            raise ValueError(f"baseline and candidate stage applicability differs for {key[0]}")

    metrics = {
        name: _paired_task_rates(
            baseline_rows,
            candidate_rows,
            name,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed + index,
        )
        for index, name in enumerate(
            ("workflow_complete", "decision_correct", "end_to_end_success"), start=1
        )
    }
    stages = sorted({stage for row in baseline_rows for stage in row["stages"]})
    stage_differences = {
        stage: _paired_task_rates(
            baseline_rows,
            candidate_rows,
            "workflow_complete",
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed + index + 3,
            stage=stage,
        )
        for index, stage in enumerate(stages, start=1)
    }
    return {
        "schema_version": 1,
        "baseline": {key: baseline[key] for key in ("run_name", "model", "design")},
        "candidate": {key: candidate[key] for key in ("run_name", "model", "design")},
        "design": {
            "agent": baseline["agent"],
            "task_clusters": baseline["design"]["n_scenarios"],
            "seeds_per_task": len(baseline["design"]["seeds"]),
            "bootstrap_unit": "task cluster; paired model seeds averaged within task",
            "bootstrap_replicates": bootstrap_replicates,
            "bootstrap_seed": bootstrap_seed,
            "uncertainty_warning": (
                "fewer than ten task clusters; interval is unstable"
                if baseline["design"]["n_scenarios"] < 10
                else None
            ),
        },
        "metrics": metrics,
        "workflow_stages": stage_differences,
        "interpretation": (
            "Differences are candidate minus baseline. Percentile intervals resample paired task "
            "clusters and average repeated seeds within each task. They describe this simulator "
            "and matched task set; they do not establish real-world performance or causality. "
            "The bootstrap share is not a p-value."
        ),
    }


def render_workflow_comparison_markdown(report: dict[str, Any]) -> str:
    """Render a concise paired comparison without exposing task content."""
    lines = [
        "# Decision agent workflow comparison",
        "",
        f"Baseline: {_markdown_cell(report['baseline']['run_name'])} "
        f"({_markdown_cell(report['baseline']['model'])}).",
        f"Candidate: {_markdown_cell(report['candidate']['run_name'])} "
        f"({_markdown_cell(report['candidate']['model'])}).",
        f"Paired task clusters: {report['design']['task_clusters']}; "
        f"bootstrap unit: {report['design']['bootstrap_unit']}.",
        "",
        "Positive differences favor the candidate. Intervals are descriptive for this matched "
        "simulator task set; they do not establish real-world performance.",
        "",
        "| Outcome | Baseline | Candidate | Difference (pp) | 95% interval (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in report["metrics"].items():
        label = _markdown_cell(name.replace("_", " ").title())
        interval = values["interval_95_percentage_points"]
        formatted_interval = (
            "not available" if interval is None else f"[{interval[0]:+.2f}, {interval[1]:+.2f}]"
        )
        lines.append(
            f"| {label} | {values['baseline_rate']:.1%} | {values['candidate_rate']:.1%} | "
            f"{values['difference_percentage_points']:+.2f} | {formatted_interval} |"
        )
        if values.get("uncertainty_warning"):
            lines.append(f"| _Warning: {_markdown_cell(values['uncertainty_warning'])}_ | | | | |")
    lines.extend(
        [
            "",
            "## Workflow stages",
            "",
            "| Stage | Baseline | Candidate | Difference (pp) | 95% interval (pp) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, values in report["workflow_stages"].items():
        interval = values["interval_95_percentage_points"]
        formatted_interval = (
            "not available" if interval is None else f"[{interval[0]:+.2f}, {interval[1]:+.2f}]"
        )
        lines.append(
            f"| {_markdown_cell(name.replace('_', ' '))} | {values['baseline_rate']:.1%} | "
            f"{values['candidate_rate']:.1%} | {values['difference_percentage_points']:+.2f} | "
            f"{formatted_interval} |"
        )
        if values.get("uncertainty_warning"):
            lines.append(f"| _Warning: {_markdown_cell(values['uncertainty_warning'])}_ | | | | |")
    lines.extend(["", report["interpretation"], ""])
    return "\n".join(lines)


def _markdown_cell(value: Any) -> str:
    text = html.escape(str(value).replace("\r", " ").replace("\n", " "), quote=False)
    return re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", text)


def write_workflow_comparison(
    report: dict[str, Any],
    json_path: str | Path | None,
    markdown_path: str | Path | None,
    input_dirs: list[str | Path],
) -> None:
    """Write paired comparison reports outside both input run directories."""
    targets = [Path(path).expanduser() for path in (json_path, markdown_path) if path is not None]
    if len(targets) != len(set(target.resolve(strict=False) for target in targets)):
        raise ValueError("JSON and Markdown outputs must use different paths")
    input_roots = [Path(path).expanduser().resolve(strict=False) for path in input_dirs]
    for target in targets:
        if target.is_symlink():
            raise ValueError(f"report output must not be a symbolic link: {target}")
        if any(target.resolve(strict=False).is_relative_to(root) for root in input_roots):
            raise ValueError("report output must be outside both run directories")
        if target.is_dir():
            raise ValueError(f"report output must be a file: {target}")
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    if json_path is not None:
        atomic_write_text(
            Path(json_path).expanduser(),
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
    if markdown_path is not None:
        atomic_write_text(
            Path(markdown_path).expanduser(), render_workflow_comparison_markdown(report)
        )


def render_workflow_scorecard_markdown(report: dict[str, Any]) -> str:
    """Render a concise, shareable report without run reasoning or raw tool outputs."""
    lines = [
        "# Decision agent workflow scorecard",
        "",
        "| Run | Agent | Model | Artifact coverage | Workflow completion | Decision grader pass | End-to-end success |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    def rate(run: dict[str, Any], key: str) -> str:
        value = run[key]
        return "Not measured" if value is None else f"{value:.1%}"

    def cell(value: Any) -> str:
        text = html.escape(str(value).replace("\r", " ").replace("\n", " "), quote=False)
        return re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", text)

    for run in report["runs"]:
        lines.append(
            f"| {cell(run['run_name'])} | {cell(run['agent'])} | {cell(run['model'])} | "
            f"{rate(run, 'artifact_coverage_rate')} | {rate(run, 'workflow_completion_rate')} | "
            f"{rate(run, 'decision_grader_pass_rate')} | {rate(run, 'end_to_end_success_rate')} |"
        )
    for run in report["runs"]:
        run_label = cell(run["run_name"])
        design = run["design"]
        fingerprint = design["source_fingerprint"] or "Not recorded"
        lines.extend(
            [
                "",
                f"## {run_label}",
                "",
                f"Model: {cell(run['model'])}. Tasks per seed: {design['n_scenarios']}. "
                f"Scenario seed: {design['scenario_seed']}. Model seeds: {cell(design['seeds'])}.",
                f"Source fingerprint: {cell(fingerprint)}.",
                "",
                "| Workflow stage | Passed | Required | Pass rate |",
                "|---|---:|---:|---:|",
            ]
        )
        for stage, values in run["workflow_stages"].items():
            rate = values["pass_rate"]
            formatted = "Not measured" if rate is None else f"{rate:.1%}"
            stage_name = str(stage).replace("_", " ")
            lines.append(
                f"| {stage_name} | {values['passed']} | {values['required']} | {formatted} |"
            )
    lines.extend(["", report["scope"], ""])
    return "\n".join(lines)


def write_workflow_scorecard(
    report: dict[str, Any],
    json_path: str | Path | None,
    markdown_path: str | Path | None,
    input_dirs: list[str | Path] | None = None,
) -> None:
    """Write requested reports atomically and reject path collisions or symlinks."""
    targets = [Path(path).expanduser() for path in (json_path, markdown_path) if path is not None]
    if len(targets) != len(set(target.resolve(strict=False) for target in targets)):
        raise ValueError("JSON and Markdown outputs must use different paths")
    input_roots = [Path(run).expanduser().resolve(strict=False) for run in (input_dirs or [])]
    for target in targets:
        if target.is_symlink():
            raise ValueError(f"report output must not be a symbolic link: {target}")
        resolved = target.resolve(strict=False)
        if any(resolved.is_relative_to(root) for root in input_roots):
            raise ValueError("report output must be outside every run directory")
        if target.is_dir():
            raise ValueError(f"report output must be a file: {target}")
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    if json_path is not None:
        target = Path(json_path).expanduser()
        atomic_write_text(
            target, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    if markdown_path is not None:
        target = Path(markdown_path).expanduser()
        atomic_write_text(target, render_workflow_scorecard_markdown(report))
