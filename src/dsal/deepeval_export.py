"""Export simulator runs into DeepEval-friendly goldens without requiring deepeval in CI.

DeepEval v3.9+ agent metrics (task completion, tool correctness) are usually LLM-judged.
This portfolio twist uses **simulator truth** for task completion and **preregistration order**
for tool correctness on the experimentation agent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dsal.abtest.agent import score_decision
from dsal.abtest.simulator import Truth

SCHEMA_VERSION = 2
REQUIRED_METRICS = ("task_completion", "tool_correctness", "tool_execution")
OUTCOME_TOOLS = frozenset(
    {
        "analyze_primary",
        "check_guardrails",
        "segment_effects",
        "effect_over_time",
    }
)


def load_events(path: str | Path) -> list[dict[str, Any]]:
    """Read an events.jsonl trace produced by dsal.tracing.EventLog."""
    records: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def tool_names_from_events(events: list[dict[str, Any]]) -> list[str]:
    """Ordered successful tool names from a decide run trace."""
    names: list[str] = []
    for record in events:
        if record.get("event") != "tool_call" or record.get("error"):
            continue
        tool = record.get("tool")
        if isinstance(tool, str):
            names.append(tool)
    return names


def failed_tool_names_from_events(events: list[dict[str, Any]]) -> list[str]:
    """Ordered failed tool names from a decide run trace."""
    names: list[str] = []
    for record in events:
        if record.get("event") != "tool_call" or not record.get("error"):
            continue
        tool = record.get("tool")
        if isinstance(tool, str):
            names.append(tool)
    return names


def split_tool_calls(tool_calls: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Return ordered successful and failed tool names from the full run trace."""
    successful: list[str] = []
    failed: list[str] = []
    for index, call in enumerate(tool_calls):
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("tool"), str)
            or type(call.get("ok")) is not bool
        ):
            raise ValueError(f"tool_calls[{index}] must contain a tool name and boolean ok status")
        (successful if call["ok"] else failed).append(call["tool"])
    return successful, failed


def preregistration_tool_gate(tool_names: list[str]) -> bool:
    """Outcome tools must appear only after freeze_plan (same gate as the agent env)."""
    if "freeze_plan" not in tool_names:
        return False
    freeze_index = tool_names.index("freeze_plan")
    return all(
        tool_names.index(name) > freeze_index for name in tool_names if name in OUTCOME_TOOLS
    )


def build_golden(
    *,
    case_id: str,
    task_input: str,
    final: dict[str, Any] | None,
    truth: Truth,
    tool_calls: list[dict[str, Any]],
    ok_steps: set[int] | None = None,
) -> dict[str, Any]:
    """Build a JSON golden compatible with optional DeepEval import scripts."""
    tool_names, failed_tool_names = split_tool_calls(tool_calls)
    scored = score_decision(final, truth, ok_steps)
    actual = {
        "decision": (final or {}).get("decision"),
        "cited_tool_steps": (final or {}).get("cited_tool_steps"),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "input": task_input,
        "actual_output": json.dumps(actual, sort_keys=True),
        "expected_output": truth.decision,
        "acceptable_outputs": sorted(truth.acceptable),
        "tools_called": tool_names,
        "metrics": {
            "task_completion": {
                "passed": scored["correct"],
                "method": "simulator truth: decision in truth.acceptable",
            },
            "tool_correctness": {
                "passed": preregistration_tool_gate(tool_names),
                "method": "freeze_plan precedes outcome tools in trace",
            },
            "tool_execution": {
                "passed": not failed_tool_names,
                "method": (
                    "all recorded tool calls succeeded"
                    if not failed_tool_names
                    else f"failed tool calls: {', '.join(failed_tool_names)}"
                ),
            },
        },
    }


def gate_passes(golden: dict[str, Any]) -> bool:
    metrics = golden.get("metrics") or {}
    return all(
        isinstance(metrics.get(name), dict) and metrics[name].get("passed") is True
        for name in REQUIRED_METRICS
    )
