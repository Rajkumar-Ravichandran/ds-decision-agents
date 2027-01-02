import json
import math

import pytest

from dsal.causal import estimators as E
from dsal.causal.agent import (
    CausalTools,
    conclude_tool,
    parse_conclusion,
    run_baseline,
    run_causal_agent,
)
from dsal.causal.evaluate import (
    read_results,
    result_row,
    run_causal_eval,
    score_conclusion,
    summarize,
)
from dsal.causal.simulator import Truth, make_scenario
from dsal.llm import FakeModel
from dsal.testing import call
from dsal.tracing import read_events

ADJ_TRUTH = Truth(5.0, "ATE", True, ["regression_adjustment", "ipw"], ["x1", "x2"], ["c"])
RESULTS = [
    {"step": 1, "tool": "describe_data"},
    {
        "step": 2,
        "tool": "regression_adjustment",
        "strategy": "regression_adjustment",
        "estimate": 5.3,
        "ci_low": 4.4,
        "ci_high": 6.2,
        "covariates": ["x1", "x2"],
    },
    {
        "step": 3,
        "tool": "regression_adjustment",
        "strategy": "regression_adjustment",
        "estimate": -6.7,
        "ci_low": -7.4,
        "ci_high": -6.0,
        "covariates": ["x1", "x2", "c"],
    },
]


def _concl(**kw):
    base = {
        "strategy": "regression_adjustment",
        "estimate": 5.3,
        "ci_low": 4.4,
        "ci_high": 6.2,
        "adjustment_set": ["x1", "x2"],
        "reasoning": "r",
        "cited_tool_steps": [2],
    }
    return parse_conclusion({**base, **kw})


def test_parse_conclusion_normalizes_loose_model_output():
    c = parse_conclusion(
        {
            "strategy": "Difference-in-Differences",
            "estimate": "4.2",
            "ci_low": None,
            "adjustment_set": "a, b",
            "cited_tool_steps": ["3", "x"],
        }
    )
    assert c.strategy == "did" and c.estimate == 4.2 and c.ci_low is None
    assert c.adjustment_set == ["a", "b"] and c.cited_tool_steps == [3]
    assert parse_conclusion({"strategy": "magic"}).strategy is None
    assert parse_conclusion(None) is None


@pytest.mark.parametrize(
    ("raw", "expected", "invalid"),
    [
        (None, None, False),
        (0.73, 0.73, False),
        ("0.73", 0.73, False),
        (True, None, True),
        (float("nan"), None, True),
        (float("inf"), None, True),
        (10**400, None, True),
        (-0.01, None, True),
        (1.01, None, True),
    ],
)
def test_identifiability_probability_parser_is_optional_and_bounded(raw, expected, invalid):
    conclusion = parse_conclusion({"strategy": "abstain", "identifiability_probability": raw})
    assert conclusion.identifiability_probability == expected
    assert conclusion.identifiability_probability_invalid is invalid


def test_saved_identifiability_probability_rejects_unrepresentable_integer():
    from dsal.causal.evaluate import _valid_identifiability_probability

    assert _valid_identifiability_probability({"identifiability_probability": 10**400}) is None


def test_identifiability_probability_is_optional_in_both_conclude_schemas():
    for tier in ("standard", "hard"):
        schema = conclude_tool(tier).spec()["function"]["parameters"]
        assert "identifiability_probability" in schema["properties"]
        assert "identifiability_probability" not in schema["required"]
        assert schema["properties"]["identifiability_probability"]["minimum"] == 0
        assert schema["properties"]["identifiability_probability"]["maximum"] == 1


def test_score_correct_adjustment():
    s = score_conclusion(_concl(), ADJ_TRUTH, RESULTS)
    assert s.correct and s.strategy_valid and s.grounded and s.citations_valid
    assert s.covered and s.abs_bias == pytest.approx(0.3)


def test_score_uses_covariates_of_the_cited_tool_not_the_claim():
    s = score_conclusion(
        _concl(estimate=-6.7, ci_low=-7.4, ci_high=-6.0, cited_tool_steps=[3]), ADJ_TRUTH, RESULTS
    )
    assert s.failure == "adjusted_post_treatment" and not s.strategy_valid
    assert s.effective_adjustment == ["x1", "x2", "c"]


def test_score_failure_labels():
    def fail(c, truth=ADJ_TRUTH, results=RESULTS):
        return score_conclusion(c, truth, results).failure

    assert fail(None) == "no_conclusion"
    assert fail(_concl(strategy="??")) == "unknown_strategy"
    assert fail(_concl(strategy="abstain")) == "unneeded_abstain"
    assert fail(_concl(strategy="difference_in_means")) == "wrong_strategy"
    assert fail(_concl(adjustment_set=["x1"]), results=RESULTS[:1]) == "missing_confounder"
    assert fail(_concl(ci_low=5.5)) == "ci_miss"
    assert fail(_concl(ci_high=None)) == "missing_estimate"
    no_id = Truth(5.0, "ATE", False, ["abstain"])
    assert fail(_concl(), truth=no_id) == "should_abstain"
    abstain = score_conclusion(_concl(strategy="abstain", cited_tool_steps=[1]), no_id, RESULTS)
    assert abstain.correct and abstain.grounded is None and abstain.citations_valid


def test_score_grounding_and_citations():
    s = score_conclusion(_concl(estimate=5.33), ADJ_TRUTH, RESULTS)
    assert s.grounded
    s = score_conclusion(_concl(estimate=5.9, cited_tool_steps=[2, 9]), ADJ_TRUTH, RESULTS)
    assert s.grounded is False and not s.citations_valid
    assert s.effective_adjustment == ["x1", "x2"]


def _row(item, family, correct, abstained, should, covered=None, bias=None, seed=0):
    return {
        "item_id": item,
        "family": family,
        "seed": seed,
        "correct": correct,
        "strategy_valid": correct,
        "abstained": abstained,
        "should_abstain": should,
        "covered": covered,
        "abs_bias": bias,
        "grounded": None if abstained else True,
        "citations_valid": True,
        "failure": "ok" if correct else "x",
        "strategy": "abstain" if abstained else "iv",
        "stopped_reason": "final",
        "repairs": [],
        "n_steps": 3,
        "latency_s": 1.0,
        "prompt_tokens": 10,
        "completion_tokens": 5,
    }


def test_summarize_abstention_and_coverage_math():
    rows = [
        _row("a", "f1", True, True, True),
        _row("b", "f1", False, True, False),
        _row("c", "f2", False, False, True, covered=False, bias=9.0),
        _row("d", "f2", True, False, False, covered=True, bias=1.0),
        _row("e", "f2", False, False, False, covered=False, bias=3.0),
    ]
    s = summarize(rows)
    assert s["accuracy"]["value"] == 0.4
    assert s["abstention_precision"] == {"n": 2, "value": 0.5, "ci95_items": [0.0, 1.0]}
    assert s["abstention_recall"]["value"] == 0.5
    assert s["coverage"]["n"] == 2 and s["coverage"]["value"] == 0.5
    assert s["mean_abs_bias"]["value"] == 2.0
    assert s["by_family"]["f1"]["abstained"] == 1.0
    assert s["tokens_per_question"] == 15


def test_identifiability_calibration_scores_all_valid_probabilities_and_reports_bad_values():
    rows = [
        _row("unidentified-certain", "f", True, True, True),
        _row("identified-certain", "f", True, False, False),
        _row("unidentified-uncertain", "f", False, True, True),
        _row("missing", "f", False, False, False),
        _row("invalid", "f", False, True, True),
        _row("flagged-invalid", "f", False, True, True),
    ]
    rows[0]["identifiability_probability"] = 0.0
    rows[1]["identifiability_probability"] = 1.0
    rows[2]["identifiability_probability"] = 0.5
    rows[4]["identifiability_probability"] = 1.2
    rows[4]["identifiability_probability_invalid"] = True
    rows[5]["identifiability_probability"] = 0.7
    rows[5]["identifiability_probability_invalid"] = True

    calibration = summarize(rows)["identifiability_calibration"]

    assert calibration["n_scored"] == 3
    assert calibration["n_missing_probability"] == 1
    assert calibration["n_invalid_probability"] == 2
    assert calibration["brier_score"]["value"] == pytest.approx(1 / 12, abs=0.0001)
    assert calibration["log_loss"]["value"] == pytest.approx(-math.log(0.5) / 3, abs=0.0001)
    assert calibration["expected_calibration_error"] == pytest.approx(1 / 6, abs=0.0001)
    assert calibration["reliability_bins"][0]["n"] == 1
    assert calibration["reliability_bins"][5]["observed_identifiable_rate"] == 0.0
    assert calibration["reliability_bins"][9]["mean_probability"] == 1.0


def test_identifiability_calibration_handles_legacy_rows_without_probabilities():
    calibration = summarize([_row("legacy", "f", True, True, True)])["identifiability_calibration"]

    assert calibration["n_scored"] == 0
    assert calibration["n_missing_probability"] == 1
    assert calibration["n_invalid_probability"] == 0
    assert calibration["brier_score"] == {"n": 0, "value": None, "ci95_items": None}
    assert calibration["expected_calibration_error"] is None


def test_identifiability_calibration_weights_scenarios_not_repeated_seeds():
    rows = [
        _row("scenario-a", "f", False, True, True, seed=0),
        _row("scenario-a", "f", False, True, True, seed=1),
        _row("scenario-b", "f", True, False, False, seed=0),
    ]
    rows[0]["identifiability_probability"] = 0.0
    rows[1]["identifiability_probability"] = 0.5
    rows[2]["identifiability_probability"] = 1.0

    calibration = summarize(rows)["identifiability_calibration"]

    assert calibration["n_scored"] == 3
    assert calibration["n_items"] == 2
    assert calibration["brier_score"]["value"] == 0.0625
    assert calibration["expected_calibration_error"] == 0.125


def test_tools_validate_inputs_and_number_results():
    sc = make_scenario("observed_confounding", 0)
    ct = CausalTools(sc)
    assert json.loads(ct.describe_data())["step"] == 1
    with pytest.raises(ValueError, match="Unknown columns"):
        ct.regression_adjustment(["nope"])
    with pytest.raises(ValueError, match="Cannot adjust"):
        ct.ipw([sc.roles["outcome"]])
    with pytest.raises(ValueError, match="panel"):
        ct.did_estimate()
    out = json.loads(ct.regression_adjustment("prior_spend, tenure_months"))
    assert out["step"] == 2 and ct.results[-1]["covariates"] == ["prior_spend", "tenure_months"]


def test_fake_model_episode_adjusts_and_concludes():
    sc = make_scenario("observed_confounding", 0)
    covs = ["prior_spend", "tenure_months"]
    e = E.regression_adjustment(sc.data, sc.roles["treatment"], sc.roles["outcome"], covs)
    model = FakeModel(
        [
            call("describe_data"),
            call("regression_adjustment", covariates=["post_thing"]),
            call("regression_adjustment", covariates=covs),
            call(
                "conclude",
                strategy="regression_adjustment",
                estimate=round(e.estimate, 2),
                ci_low=round(e.ci_low, 2),
                ci_high=round(e.ci_high, 2),
                adjustment_set=covs,
                reasoning="Opt-in driven by recorded covariates.",
                cited_tool_steps=[2],
                identifiability_probability=0.82,
            ),
        ]
    )
    res = run_causal_agent(model, sc, seed=0)
    assert res.steps[1].error and "Unknown columns" in res.steps[1].output
    assert [r["tool"] for r in res.tool_results] == ["describe_data", "regression_adjustment"]
    s = score_conclusion(res.conclusion, sc.truth, res.tool_results)
    assert s.correct and s.grounded and s.citations_valid
    row = result_row(sc, 0, res)
    calibration = summarize([row])["identifiability_calibration"]
    assert row["identifiability_probability"] == 0.82
    assert calibration["n_scored"] == 1
    assert calibration["brier_score"]["value"] == pytest.approx((0.82 - 1) ** 2)
    assert calibration["brier_score"]["ci95_items"] is None
    assert "describe_data" in str(model.seen[0][1]["content"])


def test_fake_model_episode_abstains_on_violated_pretrends():
    sc = make_scenario("did_violated", 0)
    model = FakeModel(
        [
            call("describe_data"),
            call("pretrend_test"),
            call(
                "conclude",
                strategy="abstain",
                reasoning="Pre-trends diverge.",
                cited_tool_steps=[2],
            ),
        ]
    )
    res = run_causal_agent(model, sc)
    assert json.loads(res.steps[1].output)["pretrend_p"] < 0.05
    assert score_conclusion(res.conclusion, sc.truth, res.tool_results).correct


def test_baselines_behave_as_documented():
    adjust = run_baseline(make_scenario("did_valid", 0), "adjust_all")
    assert adjust.conclusion.strategy == "regression_adjustment"
    rules = run_baseline(make_scenario("weak_instrument", 0), "design_rules")
    assert rules.conclusion.strategy == "abstain"
    with pytest.raises(ValueError):
        run_baseline(make_scenario("randomized", 0), "oracle")


def test_run_causal_eval_writes_run_dir_and_resumes(tmp_path):
    sc = make_scenario("randomized", 0)
    e = E.naive_difference(sc.data, sc.roles["treatment"], sc.roles["outcome"])
    script = [
        call("describe_data"),
        call("naive_difference"),
        call(
            "conclude",
            strategy="difference_in_means",
            estimate=e.estimate,
            ci_low=e.ci_low,
            ci_high=e.ci_high,
            reasoning="Randomized.",
            cited_tool_steps=[2],
        ),
    ]
    run_dir = run_causal_eval("fake", FakeModel(script), [0], 1, 1, runs_dir=tmp_path)
    assert {p.name for p in run_dir.iterdir()} >= {
        "config.json",
        "results.jsonl",
        "events.jsonl",
        "summary.json",
    }
    assert len(json.loads((run_dir / "config.json").read_text())["source_fingerprint"]) == 64
    (row,) = read_results(run_dir)
    assert row["correct"] and row["n_steps"] == 3 and row["family"] == "randomized"
    assert read_events(run_dir / "events.jsonl", event="final")
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["accuracy"]["value"] == 1.0 and summary["coverage"]["value"] == 1.0
    run_causal_eval("fake", FakeModel([]), [0], 1, 1, runs_dir=tmp_path)
    assert len(read_results(run_dir)) == 1


def test_run_causal_eval_rejects_changed_temperature_on_resume(tmp_path):
    run_dir = run_causal_eval(
        "resume-temperature",
        "baseline:design_rules",
        seeds=[0],
        workers=1,
        n_scenarios=1,
        temperature=0.0,
        runs_dir=tmp_path,
    )
    config_before = (run_dir / "config.json").read_text()
    results_before = (run_dir / "results.jsonl").read_text()

    with pytest.raises(ValueError, match="configuration differs from existing artifacts"):
        run_causal_eval(
            "resume-temperature",
            "baseline:design_rules",
            seeds=[0],
            workers=1,
            n_scenarios=1,
            temperature=0.7,
            runs_dir=tmp_path,
        )

    assert (run_dir / "config.json").read_text() == config_before
    assert (run_dir / "results.jsonl").read_text() == results_before


def test_run_causal_eval_resume_recovers_torn_final_result_row(tmp_path):
    run_dir = run_causal_eval(
        "torn-result-resume", "baseline:design_rules", [0], 1, 2, runs_dir=tmp_path
    )
    results_path = run_dir / "results.jsonl"
    first_complete_row = results_path.read_bytes().splitlines(keepends=True)[0]
    results_path.write_bytes(first_complete_row + b'{"item_id":"interrupted"')

    resumed_dir = run_causal_eval(
        "torn-result-resume", "baseline:design_rules", [0], 1, 2, runs_dir=tmp_path
    )

    assert resumed_dir == run_dir
    assert len(read_results(run_dir)) == 2
    assert results_path.read_bytes().endswith(b"\n")


def test_run_causal_eval_rejects_source_changes_on_resume(tmp_path, monkeypatch):
    import dsal.causal.evaluate as causal_evaluate

    monkeypatch.setattr(causal_evaluate, "source_fingerprint", lambda: "a" * 64)
    run_causal_eval(
        "resume-source",
        "baseline:design_rules",
        seeds=[0],
        workers=1,
        n_scenarios=1,
        runs_dir=tmp_path,
    )

    monkeypatch.setattr(causal_evaluate, "source_fingerprint", lambda: "b" * 64)
    with pytest.raises(ValueError, match="configuration differs from existing artifacts"):
        run_causal_eval(
            "resume-source",
            "baseline:design_rules",
            seeds=[0],
            workers=1,
            n_scenarios=1,
            runs_dir=tmp_path,
        )


def test_design_rules_baseline_fails_only_unobserved_confounding(tmp_path):
    run_dir = run_causal_eval("rules", "baseline:design_rules", [0], 4, 8, runs_dir=tmp_path)
    s = json.loads((run_dir / "summary.json").read_text())
    assert s["accuracy"]["value"] == pytest.approx(7 / 8)
    assert s["by_family"]["unobserved_confounding"]["accuracy"] == 0.0
    assert s["failures"] == {"ok": 7, "should_abstain": 1}
