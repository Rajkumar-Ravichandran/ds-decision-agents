from __future__ import annotations

import json

import pytest

from dsal.abtest.agent import rules_policy
from dsal.abtest.simulator import build_scenario, make_specs
from dsal.deepeval_export import (
    build_golden,
    failed_tool_names_from_events,
    gate_passes,
    split_tool_calls,
    tool_names_from_events,
)


def test_rules_baseline_exports_deepeval_golden() -> None:
    spec = make_specs(1, seed=0)[0]
    scenario = build_scenario(spec)
    run = rules_policy(scenario)
    golden = build_golden(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final=run.final,
        truth=scenario.truth,
        tool_calls=run.calls,
        ok_steps=run.ok_steps,
    )
    assert golden["metrics"]["task_completion"]["passed"]
    assert golden["metrics"]["tool_correctness"]["passed"]
    assert golden["metrics"]["tool_execution"]["passed"]
    assert gate_passes(golden)
    json.dumps(golden)


def test_tool_names_from_events_respects_errors() -> None:
    events = [
        {"event": "tool_call", "tool": "check_srm", "error": False},
        {"event": "tool_call", "tool": "freeze_plan", "error": False},
        {"event": "tool_call", "tool": "analyze_primary", "error": True},
        {"event": "tool_call", "tool": "analyze_primary", "error": False},
    ]
    assert tool_names_from_events(events) == ["check_srm", "freeze_plan", "analyze_primary"]
    assert failed_tool_names_from_events(events) == ["analyze_primary"]


def test_gate_rejects_goldens_without_required_failure_check() -> None:
    assert not gate_passes(
        {"metrics": {"task_completion": {"passed": True}, "tool_correctness": {"passed": True}}}
    )


def test_split_tool_calls_rejects_incomplete_statuses() -> None:
    with pytest.raises(ValueError, match="boolean ok status"):
        split_tool_calls([{"tool": "freeze_plan"}])
