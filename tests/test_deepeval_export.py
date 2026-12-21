from __future__ import annotations

import json

from dsal.abtest.agent import rules_policy
from dsal.abtest.simulator import build_scenario, make_specs
from dsal.deepeval_export import build_golden, gate_passes, tool_names_from_events


def test_rules_baseline_exports_deepeval_golden() -> None:
    spec = make_specs(1, seed=0)[0]
    scenario = build_scenario(spec)
    run = rules_policy(scenario)
    tool_names = [c["tool"] for c in run.calls if c["ok"]]
    golden = build_golden(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final=run.final,
        truth=scenario.truth,
        tool_names=tool_names,
        ok_steps=run.ok_steps,
    )
    assert golden["metrics"]["task_completion"]["passed"]
    assert golden["metrics"]["tool_correctness"]["passed"]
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
