import json

import pytest

from dsal.abtest.agent import (
    SYSTEM,
    SYSTEM_CORE,
    SYSTEM_UNPRESCRIBED,
    ABTestEnv,
    rules_policy,
    run_agent,
    score_decision,
)
from dsal.abtest.evaluate import read_results, run_abtest_eval, summarize
from dsal.abtest.simulator import Truth, build_scenario, make_specs
from dsal.llm import FakeModel, Reply
from dsal.testing import call


@pytest.fixture(scope="module")
def clean_win():
    return build_scenario(make_specs(1)[0])


def test_outcome_tools_refuse_until_plan_is_frozen(clean_win):
    env = ABTestEnv(clean_win)
    assert json.loads(env.check_srm())["step"] == 0
    with pytest.raises(PermissionError):
        env.analyze_primary()
    with pytest.raises(PermissionError):
        env.segment_effects("platform")
    assert env.gate_refusals == 2 and env.plan is None
    with pytest.raises(ValueError, match="preregisters"):
        env.freeze_plan("latency_ms")
    assert env.plan is None
    frozen = json.loads(env.freeze_plan("minutes", "welch", segments=["platform"]))
    assert frozen["plan_hash"] == env.plan_hash and len(env.plan_hash) == 16
    with pytest.raises(ValueError, match="cannot be changed"):
        env.freeze_plan("minutes", "cuped")
    assert env.plan.method == "welch"
    primary = json.loads(env.analyze_primary())
    assert primary["method"] == "welch" and primary["ci_low"] > 0
    assert json.loads(env.segment_effects("user_type"))["preregistered"] is False
    assert env.ok_steps() == {0, 4, 6, 7}


def test_plan_hash_is_deterministic(clean_win):
    a, b = ABTestEnv(clean_win), ABTestEnv(clean_win)
    a.freeze_plan("minutes", "cuped")
    b.freeze_plan("minutes", "cuped")
    assert a.plan_hash == b.plan_hash
    c = ABTestEnv(clean_win)
    c.freeze_plan("minutes", "welch")
    assert c.plan_hash != a.plan_hash


def test_score_decision():
    truth = Truth("hold", ("hold", "stop"), "guardrail_regression", "guardrail_regression", 0.05)
    s = score_decision({"decision": "Stop ", "cited_tool_steps": [0, 9]}, truth, {0, 1})
    assert s["correct"] and not s["exact"] and s["citation_validity"] == 0.5
    ship = score_decision({"decision": "ship"}, truth)
    assert ship["false_ship"] and not ship["correct"]
    assert score_decision(None, truth)["decision"] == "none"
    assert score_decision({"decision": "maybe"}, truth)["decision"].startswith("invalid")
    abst = Truth("invalid_experiment", ("invalid_experiment",), "srm", "srm", 0.0)
    s = score_decision({"decision": "insufficient_evidence"}, abst)
    assert s["abstained"] and s["should_abstain"] and not s["correct"]


def _script(decision: str = "ship") -> list[Reply]:
    return [
        call("check_srm"),
        call("power_analysis"),
        call("analyze_primary"),
        call("freeze_plan", primary_metric="minutes", method="cuped"),
        call("analyze_primary"),
        call("check_guardrails"),
        call("segment_effects", segment="platform"),
        call("effect_over_time"),
        call(
            "decide",
            decision=decision,
            primary_effect=0.05,
            reasoning="significant lift, guardrails fine",
            cited_tool_steps=[0, 4, 5, 7],
        ),
    ]


def test_end_to_end_fake_episode(clean_win):
    events = []
    res = run_agent(FakeModel(_script()), clean_win, emit=lambda e, **d: events.append(e))
    assert res.final["decision"] == "ship"
    assert res.gate_refusals == 1 and res.plan_hash
    assert res.episode.steps[2].error and "locked" in res.episode.steps[2].output
    s = score_decision(res.final, clean_win.truth, res.ok_steps)
    assert s["correct"] and s["citation_validity"] == 1.0
    assert events.count("tool_call") == 8 and events[-1] == "final"


def test_unprescribed_style_removes_workflow_order_but_keeps_common_policy(clean_win):
    model = FakeModel(_script())

    result = run_agent(model, clean_win, prompt_style="unprescribed")

    assert result.final["decision"] == "ship"
    assert model.seen[0][0]["content"] == SYSTEM_UNPRESCRIBED
    assert "Decisions:" in SYSTEM_UNPRESCRIBED
    assert "below 0.001" in SYSTEM_UNPRESCRIBED
    assert "below 0.001" in SYSTEM
    assert SYSTEM.startswith(SYSTEM_CORE)
    assert SYSTEM_UNPRESCRIBED.startswith(SYSTEM_CORE)
    assert "freeze an analysis plan before accessing outcome data" in SYSTEM_UNPRESCRIBED
    assert "Workflow:" not in SYSTEM_UNPRESCRIBED
    assert "Workflow:" in SYSTEM


def test_run_agent_rejects_unknown_prompt_style(clean_win):
    with pytest.raises(ValueError, match="prompt_style must be one of guided, unprescribed"):
        run_agent(FakeModel([]), clean_win, prompt_style="minimal")


def test_rules_policy_respects_gate(clean_win):
    res = rules_policy(clean_win)
    assert res.final["decision"] == "ship" and res.gate_refusals == 0
    assert [c["tool"] for c in res.calls][:3] == ["check_srm", "power_analysis", "freeze_plan"]


def test_eval_run_writes_run_dir(tmp_path):
    model = FakeModel(_script("ship") + _script("ship"))
    run_dir = run_abtest_eval(
        "t",
        model,
        seeds=[0],
        workers=1,
        n_scenarios=2,
        scenario_seed=17,
        prompt_style="unprescribed",
        run_dir=tmp_path / "r",
    )
    rows = read_results(run_dir)
    assert {r["scenario_id"] for r in rows} == {"clean_win-00", "clean_null-00"}
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["accuracy"] == 0.5 and summary["false_ship_rate"] == 1.0
    assert summary["rules_baseline_accuracy"] == 1.0 and summary["gate_refusals"] == 2
    config = json.loads((run_dir / "config.json").read_text())
    assert len(config["source_fingerprint"]) == 64
    assert config["prompt_style"] == "unprescribed"
    assert config["scenario_seed"] == 17
    assert {row["prompt_style"] for row in rows} == {"unprescribed"}
    assert (run_dir / "events.jsonl").exists() and (run_dir / "config.json").exists()
    assert summarize(rows) == summary
    # resumable: nothing left to do, so the empty FakeModel is never called
    run_abtest_eval(
        "t",
        FakeModel([]),
        seeds=[0],
        workers=1,
        n_scenarios=2,
        scenario_seed=17,
        prompt_style="unprescribed",
        run_dir=run_dir,
    )
    assert len(read_results(run_dir)) == 2


def test_rules_eval_and_abstention_metrics(tmp_path):
    run_dir = run_abtest_eval("r", "rules", seeds=[0], workers=2, n_scenarios=5, run_dir=tmp_path)
    s = json.loads((run_dir / "summary.json").read_text())
    assert s["accuracy"] == 1.0 and s["false_ship_rate"] == 0.0
    assert s["abstention"]["precision"] == 1.0 and s["abstention"]["recall"] == 1.0
    assert s["tokens_per_decision"] == 0


def test_rules_eval_resume_recovers_torn_final_result_row(tmp_path):
    run_dir = run_abtest_eval(
        "torn-result-resume", "rules", seeds=[0], workers=1, n_scenarios=2, run_dir=tmp_path
    )
    results_path = run_dir / "results.jsonl"
    first_complete_row = results_path.read_bytes().splitlines(keepends=True)[0]
    results_path.write_bytes(first_complete_row + b'{"scenario_id":"interrupted"')

    resumed_dir = run_abtest_eval(
        "torn-result-resume", "rules", seeds=[0], workers=1, n_scenarios=2, run_dir=tmp_path
    )

    assert resumed_dir == run_dir
    assert len(read_results(run_dir)) == 2
    assert results_path.read_bytes().endswith(b"\n")


def test_rules_baseline_accuracy_uses_each_seeded_run(tmp_path):
    run_dir = run_abtest_eval(
        "baseline-rate", "rules", seeds=[0], workers=1, n_scenarios=2, run_dir=tmp_path / "run"
    )
    rows = read_results(run_dir)
    rows[0]["rules_correct"] = True
    rows[1]["rules_correct"] = False
    rows[1]["family"] = rows[0]["family"]
    rows.append({**rows[0], "seed": 1, "rules_correct": False})

    summary = summarize(rows)

    assert summary["rules_baseline_accuracy"] == pytest.approx(1 / 3, abs=0.0001)
    assert summary["rules_baseline_by_trap"][rows[0]["family"]] == pytest.approx(1 / 3, abs=0.0001)


def test_rules_baseline_cannot_claim_unprescribed_prompt_style(tmp_path):
    with pytest.raises(ValueError, match="require an LLM model"):
        run_abtest_eval(
            "rules-unprescribed",
            model="rules",
            seeds=[0],
            workers=1,
            n_scenarios=1,
            prompt_style="unprescribed",
            run_dir=tmp_path / "rules",
        )


def test_eval_does_not_mix_prompt_styles_when_resuming_a_run(tmp_path):
    run_dir = run_abtest_eval(
        "guided-resume",
        FakeModel(_script()),
        seeds=[0],
        workers=1,
        n_scenarios=1,
        prompt_style="guided",
        run_dir=tmp_path / "guided-resume",
    )
    original_results = (run_dir / "results.jsonl").read_text()

    with pytest.raises(ValueError, match="configuration differs from existing artifacts"):
        run_abtest_eval(
            "guided-resume",
            FakeModel([]),
            seeds=[0],
            workers=1,
            n_scenarios=1,
            prompt_style="unprescribed",
            run_dir=run_dir,
        )

    assert json.loads((run_dir / "config.json").read_text())["prompt_style"] == "guided"
    assert (run_dir / "results.jsonl").read_text() == original_results


def test_eval_retries_crashed_rows_when_resuming(tmp_path, monkeypatch):
    import dsal.abtest.evaluate as evaluate

    attempts = 0

    def fail_then_succeed(model, scenario, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary local model failure")
        return evaluate.rules_policy(scenario)

    monkeypatch.setattr(evaluate, "run_agent", fail_then_succeed)
    run_dir = tmp_path / "retry-crash"
    model = FakeModel([])
    options = {
        "seeds": [0],
        "workers": 1,
        "n_scenarios": 1,
        "prompt_style": "guided",
        "run_dir": run_dir,
    }

    run_abtest_eval("retry-crash", model, **options)
    first = read_results(run_dir)
    assert len(first) == 1 and first[0]["stopped_reason"] == "crash"
    prior_events = (run_dir / "events.jsonl").read_text()

    run_abtest_eval("retry-crash", model, **options)

    retried = read_results(run_dir)
    assert len(retried) == 1 and retried[0]["stopped_reason"] == "final"
    assert retried[0]["correct"] is True
    assert attempts == 2
    assert (run_dir / "events.jsonl").read_text().startswith(prior_events)
