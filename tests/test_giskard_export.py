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
    case = build_test_case(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final=run.final,
        truth=scenario.truth,
        tool_calls=run.calls,
        ok_steps=run.ok_steps,
    )
    golden = build_golden(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final=run.final,
        truth=scenario.truth,
        tool_calls=run.calls,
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
    golden = build_golden(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final=run.final,
        truth=scenario.truth,
        tool_calls=run.calls,
        ok_steps=run.ok_steps,
    )
    case = from_deepeval_golden(golden)
    assert golden_and_suite_match(golden, case)


def test_failed_tool_calls_are_exported_as_failed_checks() -> None:
    spec = make_specs(1, seed=0)[0]
    scenario = build_scenario(spec)
    run = rules_policy(scenario)
    tool_calls = [*run.calls, {"step": len(run.calls), "tool": "analyze_primary", "ok": False}]
    golden = build_golden(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final=run.final,
        truth=scenario.truth,
        tool_calls=tool_calls,
        ok_steps=run.ok_steps,
    )
    case = from_deepeval_golden(golden)
    tool_check = next(check for check in case["checks"] if check["name"] == "tool_execution")
    assert tool_check["status"] == "FAIL"
    assert "analyze_primary" in tool_check["detail"]
    assert not gate_passes(golden)
    assert not case_passes(case)
    assert suite_pass_rate(build_suite(suite_id="failed-tool", cases=[case])) == 0.0


def test_incorrect_decision_is_a_failed_task_check() -> None:
    spec = make_specs(1, seed=0)[0]
    scenario = build_scenario(spec)
    run = rules_policy(scenario)
    case = build_test_case(
        case_id=spec.id,
        task_input=scenario.brief.to_text(),
        final={**run.final, "decision": "invalid_experiment"},
        truth=scenario.truth,
        tool_calls=run.calls,
        ok_steps=run.ok_steps,
    )
    assert not case_passes(case)
    task_check = next(check for check in case["checks"] if check["name"] == "task_completion")
    assert task_check["status"] == "FAIL"


def test_malformed_deepeval_metric_is_rejected() -> None:
    from pytest import raises

    with raises(ValueError, match="boolean passed value"):
        from_deepeval_golden(
            {
                "metrics": {
                    "task_completion": {"passed": "false"},
                    "tool_correctness": {"passed": True},
                    "tool_execution": {"passed": True},
                }
            }
        )


def test_incomplete_deepeval_metrics_are_rejected() -> None:
    from pytest import raises

    with raises(ValueError, match="missing required checks"):
        from_deepeval_golden({"metrics": {"tool_execution": {"passed": True}}})
