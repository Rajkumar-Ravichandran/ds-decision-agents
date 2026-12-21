from __future__ import annotations

import json

from dsal.abtest.agent import rules_policy
from dsal.abtest.simulator import build_scenario, make_specs
from dsal.deepeval_export import build_golden, gate_passes
from dsal.giskard_export import (
    build_suite,
    build_test_case,
    case_passes,
    from_deepeval_golden,
    golden_and_suite_match,
    suite_pass_rate,
)


def test_rules_baseline_giskard_suite() -> None:
    spec = make_specs(1, seed=0)[0]
    scenario = build_scenario(spec)
    run = rules_policy(scenario)
    tool_names = [c["tool"] for c in run.calls if c["ok"]]
    case = build_test_case(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final=run.final,
        truth=scenario.truth,
        tool_names=tool_names,
        ok_steps=run.ok_steps,
    )
    golden = build_golden(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final=run.final,
        truth=scenario.truth,
        tool_names=tool_names,
        ok_steps=run.ok_steps,
    )
    assert case_passes(case)
    assert golden_and_suite_match(golden, case)
    suite = build_suite(suite_id="rules-smoke", cases=[case])
    assert suite_pass_rate(suite) == 1.0
    assert gate_passes(golden)
    json.dumps(suite)


def test_from_deepeval_golden_round_trip() -> None:
    spec = make_specs(1, seed=3)[0]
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
    case = from_deepeval_golden(golden)
    assert golden_and_suite_match(golden, case)
