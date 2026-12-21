"""Export simulator truth into Giskard-check-shaped suites without giskard in CI.

Giskard v3 agent checks are often dynamic and LLM-assisted. This twist keeps
PASS/FAIL from simulator scoring and preregistration tool order only.
"""

from __future__ import annotations

from typing import Any

from dsal.abtest.agent import score_decision
from dsal.abtest.simulator import Truth
from dsal.deepeval_export import (
    REQUIRED_METRICS,
    gate_passes,
    preregistration_tool_gate,
    split_tool_calls,
)

SCHEMA_VERSION = 2


def _status(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def build_test_case(
    *,
    case_id: str,
    task_input: str,
    final: dict[str, Any] | None,
    truth: Truth,
    tool_calls: list[dict[str, Any]],
    ok_steps: set[int] | None = None,
) -> dict[str, Any]:
    """One test case with explicit check results (Giskard CheckStatus naming)."""
    tool_names, failed_tool_names = split_tool_calls(tool_calls)
    scored = score_decision(final, truth, ok_steps)
    tool_gate = preregistration_tool_gate(tool_names)
    return {
        "schema_version": SCHEMA_VERSION,
        "id": case_id,
        "input": task_input,
        "checks": [
            {
                "name": "task_completion",
                "status": _status(scored["correct"]),
                "detail": "simulator truth: decision in truth.acceptable",
            },
            {
                "name": "preregistration_tool_order",
                "status": _status(tool_gate),
                "detail": "freeze_plan precedes outcome tools in trace",
            },
            {
                "name": "tool_execution",
                "status": _status(not failed_tool_names),
                "detail": (
                    "all recorded tool calls succeeded"
                    if not failed_tool_names
                    else f"failed tool calls: {', '.join(failed_tool_names)}"
                ),
            },
        ],
    }


def build_suite(*, suite_id: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        raise ValueError("suite needs at least one test case")
    return {
        "schema_version": SCHEMA_VERSION,
        "producer": "dsal.giskard_export",
        "suite_id": suite_id,
        "test_cases": cases,
    }


def case_passes(case: dict[str, Any]) -> bool:
    checks = case.get("checks") or []
    return bool(checks) and all(item.get("status") == "PASS" for item in checks)


def suite_pass_rate(suite: dict[str, Any]) -> float:
    cases = suite.get("test_cases") or []
    if not cases:
        return 0.0
    passed = sum(1 for case in cases if case_passes(case))
    return passed / len(cases)


def from_deepeval_golden(golden: dict[str, Any]) -> dict[str, Any]:
    """Build a single Giskard-shaped test case from an existing deepeval golden."""
    metrics = golden.get("metrics") or {}
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("golden metrics must be a non-empty object")
    missing = set(REQUIRED_METRICS) - metrics.keys()
    if missing:
        raise ValueError(
            f"golden metrics are missing required checks: {', '.join(sorted(missing))}"
        )
    checks = []
    for name, payload in metrics.items():
        if (
            not isinstance(name, str)
            or not isinstance(payload, dict)
            or type(payload.get("passed")) is not bool
        ):
            raise ValueError("each golden metric must have a string name and boolean passed value")
        checks.append(
            {
                "name": name,
                "status": _status(payload["passed"]),
                "detail": str(payload.get("method", "")),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "id": golden.get("case_id", "case"),
        "input": golden.get("input", ""),
        "checks": checks,
    }


def golden_and_suite_match(golden: dict[str, Any], case: dict[str, Any]) -> bool:
    """True when Giskard export agrees with deepeval gate."""
    return case_passes(case) == gate_passes(golden)
