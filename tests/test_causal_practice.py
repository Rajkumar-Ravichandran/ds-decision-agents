from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from dsal.causal.practice import (
    PRACTICE_TOOL_LIMITS,
    play_scenario,
    practice_causal,
    socratic_design_check,
)
from dsal.causal.simulator import make_scenario
from dsal.decide_cli import app


def _action(tool: str, arguments: dict) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


def test_practice_grades_an_abstention_without_showing_ground_truth():
    scenario = make_scenario("unobserved_confounding", 0, seed=200_000)
    assert not scenario.truth.identifiable
    answers = iter(
        (
            _action("describe_data", {}),
            _action(
                "conclude",
                {
                    "strategy": "abstain",
                    "reasoning": "The assignment process leaves an unmeasured confounder.",
                    "cited_tool_steps": [1],
                },
            ),
        )
    )
    output: list[str] = []

    score = play_scenario(scenario, ask=lambda _: next(answers), say=output.append)

    assert score is not None and score.correct and score.citations_valid
    rendered = "\n".join(output)
    assert "truth" not in rendered.lower()
    assert "should_abstain" not in rendered
    assert "valid_strategies" not in rendered


def test_practice_reprompts_bad_json_and_stops_cleanly():
    scenario = make_scenario("randomized", 0, seed=200_000)
    answers = iter(("not-json", "quit"))
    output: list[str] = []

    result = play_scenario(scenario, ask=lambda _: next(answers), say=output.append)

    assert result is None
    assert any("valid JSON object" in line for line in output)


def test_practice_stops_after_three_invalid_json_actions():
    scenario = make_scenario("randomized", 0, seed=200_000)
    answers = iter(("{", "no", "[]"))
    output: list[str] = []

    result = play_scenario(scenario, ask=lambda _: next(answers), say=output.append)

    assert result is None
    assert any("Too many invalid actions" in line for line in output)


def test_practice_stops_after_three_unknown_tools():
    scenario = make_scenario("randomized", 0, seed=200_000)
    answers = iter([_action("unknown", {})] * 3)
    output: list[str] = []

    result = play_scenario(scenario, ask=lambda _: next(answers), say=output.append)

    assert result is None
    assert sum("Unknown tool" in line for line in output) == 3
    assert any("Too many invalid actions" in line for line in output)


def test_practice_enforces_evidence_tool_limit():
    scenario = make_scenario("unobserved_confounding", 0, seed=200_000)
    answers = iter(
        [
            *([_action("describe_data", {})] * (PRACTICE_TOOL_LIMITS["standard"] + 1)),
            _action(
                "conclude",
                {
                    "strategy": "abstain",
                    "reasoning": "No defensible identification strategy is available.",
                    "cited_tool_steps": [1],
                },
            ),
        ]
    )
    output: list[str] = []

    score = play_scenario(scenario, ask=lambda _: next(answers), say=output.append)

    assert score is not None and score.correct
    assert any("Tool limit reached" in line for line in output)


@pytest.mark.parametrize("tier", ["unknown", "expert"])
def test_practice_rejects_unknown_tier(tier):
    with pytest.raises(ValueError, match="tier must be"):
        practice_causal(tier=tier, ask=lambda _: "quit", say=lambda _: None)


@pytest.mark.parametrize("rounds", [0, 41, -1, 1.5, True])
def test_practice_rejects_invalid_round_count(rounds):
    with pytest.raises(ValueError, match="rounds must be"):
        practice_causal(rounds=rounds, ask=lambda _: "quit", say=lambda _: None)


def test_cli_practice_causal_runs_without_a_model_call():
    result = CliRunner().invoke(
        app,
        ["practice-causal", "--rounds", "1", "--tier", "standard"],
        input="quit\n",
    )
    assert result.exit_code == 0
    assert "Causal case 1/1" in result.output
    assert "Action JSON" in result.output
    assert "Practice session stopped." in result.output


def test_socratic_design_check_uses_known_truth_and_records_first_try():
    scenario = make_scenario("randomized", 0, seed=200_000)
    output: list[str] = []
    result = socratic_design_check(
        scenario, ask=lambda _: "yes, assignment was random", say=output.append
    )
    assert result == (True, True)
    assert any("matches the simulator's design label" in line for line in output)


def test_socratic_third_response_rechecks_before_revealing_truth():
    scenario = make_scenario("unobserved_confounding", 0, seed=200_000)
    answers = iter(("yes", "yes", "no"))
    timeline: list[str] = []

    def ask(prompt: str) -> str:
        timeline.append(f"ASK: {prompt}")
        answer = next(answers)
        timeline.append(f"ANSWER: {answer}")
        return answer

    result = socratic_design_check(scenario, ask=ask, say=timeline.append)
    assert result == (False, True)
    assert sum("Focus on" in line or "Compare the evidence" in line for line in timeline) == 2
    recheck_index = next(
        i for i, line in enumerate(timeline) if "Re-check from this evidence" in line
    )
    reveal_index = next(
        i for i, line in enumerate(timeline) if "known label is not identifiable" in line
    )
    assert recheck_index < reveal_index
    recheck_answer_index = next(i for i, line in enumerate(timeline) if line == "ANSWER: no")
    assert recheck_answer_index < reveal_index
    assert len([line for line in timeline if line.startswith("ANSWER:")]) == 3
    before_recheck = "\n".join(timeline[:recheck_index]).lower()
    assert "known label" not in before_recheck
    assert "simulated valid strategies" not in before_recheck
    assert "valid instrument" not in before_recheck
    assert any("re-check matches" in line.lower() for line in timeline)


def test_socratic_design_check_can_stop_without_a_grade():
    scenario = make_scenario("randomized", 0, seed=200_000)
    assert socratic_design_check(scenario, ask=lambda _: "quit", say=lambda _: None) is None


def test_socratic_design_check_marks_failed_recheck_as_not_understood():
    scenario = make_scenario("unobserved_confounding", 0, seed=200_000)
    answers = iter(("yes", "yes", "yes"))
    timeline: list[str] = []

    def ask(prompt: str) -> str:
        timeline.append(f"ASK: {prompt}")
        answer = next(answers)
        timeline.append(f"ANSWER: {answer}")
        return answer

    result = socratic_design_check(scenario, ask=ask, say=timeline.append)
    assert result == (False, False)
    recheck_index = next(
        i for i, line in enumerate(timeline) if "Re-check from this evidence" in line
    )
    reveal_index = next(
        i for i, line in enumerate(timeline) if "known label is not identifiable" in line
    )
    assert recheck_index < reveal_index
    recheck_answer_index = next(
        i for i, line in enumerate(timeline) if i > recheck_index and line == "ANSWER: yes"
    )
    assert recheck_answer_index < reveal_index


def test_socratic_practice_reports_learning_separately_from_case_score(monkeypatch):
    scenario = make_scenario("randomized", 0, seed=200_000)
    monkeypatch.setattr(
        "dsal.causal.practice.generate_scenarios",
        lambda rounds, seed, tier: [scenario],
    )
    answers = iter(("yes", "quit"))
    result = practice_causal(
        rounds=1,
        scenario_seed=200_000,
        socratic=True,
        ask=lambda _: next(answers),
        say=lambda _: None,
    )
    assert result["learning_checks"] == 1
    assert result["learning_first_try_correct"] == 1
    assert result["learning_understood"] == 1
    assert result["learning_understood_after_help"] == 0
    assert result["completed"] == 0


def test_socratic_practice_counts_success_after_help_separately(monkeypatch):
    scenario = make_scenario("unobserved_confounding", 0, seed=200_000)
    monkeypatch.setattr(
        "dsal.causal.practice.generate_scenarios",
        lambda rounds, seed, tier: [scenario],
    )
    answers = iter(("yes", "yes", "no", "quit"))
    result = practice_causal(
        rounds=1,
        scenario_seed=200_000,
        socratic=True,
        ask=lambda _: next(answers),
        say=lambda _: None,
    )
    assert result["learning_checks"] == 1
    assert result["learning_first_try_correct"] == 0
    assert result["learning_understood"] == 1
    assert result["learning_understood_after_help"] == 1


def test_cli_practice_causal_accepts_socratic_option():
    result = CliRunner().invoke(
        app,
        ["practice-causal", "--rounds", "1", "--socratic"],
        input="quit\n",
    )
    assert result.exit_code == 0
    assert "Socratic check" in result.output
    assert "Socratic checks: 0/0" in result.output
