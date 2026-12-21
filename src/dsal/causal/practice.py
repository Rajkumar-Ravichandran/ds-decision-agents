"""Interactive human practice using the causal simulator and deterministic grader."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from dsal.causal.agent import (
    CausalTools,
    conclude_tool,
    parse_conclusion,
    system_prompt,
    user_prompt,
)
from dsal.causal.evaluate import CausalScore, score_conclusion
from dsal.causal.simulator import Scenario, generate_scenarios

PRACTICE_TIERS = ("standard", "hard")
PRACTICE_MAX_ROUNDS = {"standard": 40, "hard": 40}
PRACTICE_TOOL_LIMITS = {"standard": 11, "hard": 15}


def practice_causal(
    rounds: int = 5,
    scenario_seed: int = 200_000,
    tier: str = "standard",
    socratic: bool = False,
    ask: Callable[[str], str] = input,
    say: Callable[[str], Any] = print,
) -> dict[str, int | float]:
    """Play deterministic causal-inference cases without a model or API call."""
    if tier not in PRACTICE_TIERS:
        raise ValueError(f"tier must be one of {', '.join(PRACTICE_TIERS)}")
    if (
        isinstance(rounds, bool)
        or not isinstance(rounds, int)
        or not 1 <= rounds <= PRACTICE_MAX_ROUNDS[tier]
    ):
        raise ValueError(f"rounds must be between 1 and {PRACTICE_MAX_ROUNDS[tier]}")
    scenarios = generate_scenarios(rounds, seed=scenario_seed, tier=tier)
    completed = correct = 0
    reward_sum = 0.0
    learning_checks = first_try_correct = understood = understood_after_help = 0

    for index, scenario in enumerate(scenarios, start=1):
        say(f"\n=== Causal case {index}/{rounds} · {scenario.id} · {tier} ===\n")
        if socratic:
            check = socratic_design_check(scenario, ask=ask, say=say)
            if check is None:
                say("Practice session stopped.")
                break
            learning_checks += 1
            first_try_correct += int(check[0])
            understood += int(check[1])
            understood_after_help += int(check[1] and not check[0])
            say(
                "Learning check: correct on first try."
                if check[0]
                else "Learning check: re-check passed after help."
                if check[1]
                else "Learning check: review this design concept again."
            )
        score = play_scenario(scenario, ask=ask, say=say)
        if score is None:
            say("Practice session stopped.")
            break
        reward = 1.0 if score.correct else 0.4 if score.strategy_valid else 0.0
        completed += 1
        correct += int(score.correct)
        reward_sum += reward
        if score.correct:
            say("Correct · reward 1.00")
        elif score.strategy_valid:
            say("Valid strategy · conclusion needs more support · reward 0.40")
        else:
            say("Not correct · reward 0.00")
        say(f"Citation check: {'passed' if score.citations_valid else 'review your citations'}")

    summary = {
        "completed": completed,
        "correct": correct,
        "mean_reward": round(reward_sum / completed, 4) if completed else 0.0,
    }
    if socratic:
        summary["learning_checks"] = learning_checks
        summary["learning_first_try_correct"] = first_try_correct
        summary["learning_understood"] = understood
        summary["learning_understood_after_help"] = understood_after_help
        say(
            f"Socratic checks: {understood}/{learning_checks} understood; "
            f"{understood_after_help} after help; "
            f"{first_try_correct}/{learning_checks} passed on the first try."
        )
    say(
        f"\nSession result: {correct}/{completed} correct · "
        f"mean reward {summary['mean_reward']:.2f}"
    )
    return summary


def socratic_design_check(
    scenario: Scenario,
    ask: Callable[[str], str] = input,
    say: Callable[[str], Any] = print,
) -> tuple[bool, bool] | None:
    """Ask one bounded design question and use known simulator truth to guide retries."""
    say("Socratic check: read the scenario, then answer one question before using tools.")
    say(f"Question: {scenario.question}\nContext: {scenario.context}")
    prompt = "Can the available design identify a causal effect? Answer yes or no."
    hints = (
        "Focus on how treatment was assigned and whether a valid comparison is available.",
        "Compare the evidence in the scenario with the assumptions needed for a causal claim.",
    )
    for attempt in range(3):
        try:
            answer = ask(f"\n{prompt}\n> ")
        except (EOFError, KeyboardInterrupt):
            return None
        normalized = answer.strip().lower()
        if normalized in {"quit", "exit", ":q"}:
            return None
        answer_head = normalized.split(maxsplit=1)[0].strip(".,:;") if normalized else ""
        if answer_head in {"yes", "y"}:
            predicted = True
        elif answer_head in {"no", "n"}:
            predicted = False
        else:
            predicted = None
        if predicted is scenario.truth.identifiable:
            if attempt == 0:
                say(
                    "That matches the simulator's design label. Now inspect the evidence with the tools."
                )
                return True, True
            if attempt == 1:
                say("That matches. Use the tools to inspect the evidence and test your conclusion.")
                return False, True
            say(
                "The re-check matches. The simulator's known label is "
                + ("identifiable." if scenario.truth.identifiable else "not identifiable.")
            )
            say(
                "The simulated valid strategies are: "
                + ", ".join(scenario.truth.valid_strategies)
                + "."
            )
            say("Now inspect the evidence with the tools.")
            return False, True
        if attempt == 0:
            say(hints[0])
            continue
        if attempt == 1:
            say(hints[1])
            prompt = (
                "Re-check from this evidence: is a causal effect identifiable? Answer yes or no."
            )
            continue
        say(
            "The simulator's known label is "
            + ("identifiable." if scenario.truth.identifiable else "not identifiable.")
        )
        say(
            "The simulated valid strategies are: "
            + ", ".join(scenario.truth.valid_strategies)
            + "."
        )
        say("Use the tools to inspect the design, then submit a scored conclusion.")
    return False, False


def play_scenario(
    scenario: Scenario,
    ask: Callable[[str], str] = input,
    say: Callable[[str], Any] = print,
) -> CausalScore | None:
    """Run one interactive case. Return None when the user stops before a conclusion."""
    tools = CausalTools(scenario)
    available = {tool.name: tool for tool in tools.tools()}
    finish = conclude_tool(scenario.tier)
    say(system_prompt(scenario))
    say(user_prompt(scenario))
    say("\nAvailable tools\n")
    for tool in [*available.values(), finish]:
        say(json.dumps(tool.spec(), indent=2, sort_keys=True))
    say(
        "\nEnter one JSON object per action, for example "
        '{"tool":"describe_data","arguments":{}}. '
        "Type 'quit' to stop."
    )

    invalid_inputs = 0

    def reject(message: str) -> bool:
        nonlocal invalid_inputs
        invalid_inputs += 1
        say(message)
        if invalid_inputs >= 3:
            say("Too many invalid actions. This case is stopped without a score.")
            return True
        return False

    while True:
        try:
            raw = ask("\nAction JSON\n> ")
        except (EOFError, KeyboardInterrupt):
            return None
        if raw.strip().lower() in {"quit", "exit", ":q"}:
            return None
        try:
            action = json.loads(raw)
        except json.JSONDecodeError:
            action = None
        if not isinstance(action, dict):
            if reject("Enter a valid JSON object with 'tool' and 'arguments' fields."):
                return None
            continue

        name = action.get("tool")
        arguments = action.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            if reject("'tool' must be a name and 'arguments' must be a JSON object."):
                return None
            continue
        if name == finish.name:
            conclusion = parse_conclusion(arguments)
            if conclusion is None or conclusion.strategy is None:
                if reject("Use a strategy from the conclusion schema and try again."):
                    return None
                continue
            return score_conclusion(conclusion, scenario.truth, tools.results)
        if name not in available:
            if reject(f"Unknown tool {name!r}. Use one of the listed tools or conclude."):
                return None
            continue
        if len(tools.results) >= PRACTICE_TOOL_LIMITS[scenario.tier]:
            if reject("Tool limit reached. Submit your conclusion with the 'conclude' tool."):
                return None
            continue

        try:
            result = available[name].fn(**arguments)
        except Exception as exc:
            if reject(f"Tool error ({type(exc).__name__}): {exc}"):
                return None
            continue
        invalid_inputs = 0
        say(f"\n{name} result\n{result}")
