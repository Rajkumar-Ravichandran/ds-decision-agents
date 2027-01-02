import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dsal.decide_cli import app
from dsal.workflow_scorecard import evaluate_workflow_scorecard, render_workflow_scorecard_markdown


def _step(index, tool, success=True):
    return {"step": index, "tool": tool, "success": success}


def _write_run(path: Path, kind: str, rows: list[dict], *, n=None, **config_updates):
    path.mkdir()
    config = {
        "name": path.name,
        "model": "local-test-model",
        "seeds": [0],
        "n_scenarios": n if n is not None else len(rows),
        "scenario_seed": 0,
        **config_updates,
    }
    if kind == "abtest":
        config["kind"] = "abtest"
    (path / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8")
    (path / "results.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )


def _abtest_row(item="clean_win-00", *, correct=True, trace=None):
    tools = ["check_srm", "power_analysis", "freeze_plan", "analyze_primary", "check_guardrails"]
    return {
        "scenario_id": item,
        "seed": 0,
        "family": "clean_win",
        "decision": "ship" if correct else "stop",
        "correct": correct,
        "plan_frozen": True,
        "gate_refusals": 0,
        "n_cited": 3,
        "citation_validity": 1.0,
        "stopped_reason": "final",
        "workflow_trace": trace
        if trace is not None
        else [_step(i, tool) for i, tool in enumerate(tools)],
    }


def _rca_row(item="change-00", *, trace=None, truth=None, correct=True):
    normal_truth = {
        "is_real_change": True,
        "is_expected": False,
        "is_data_issue": False,
        "root_causes": [],
    }
    return {
        "item_id": item,
        "seed": 0,
        "family": "incident",
        "truth": truth or normal_truth,
        "report": {"is_real_change": True, "root_causes": []},
        "score": {"exact_match": correct},
        "stopped_reason": "final",
        "workflow_trace": trace
        if trace is not None
        else [
            _step(0, "test_change"),
            _step(1, "check_completeness"),
            _step(2, "known_events"),
            _step(3, "contributions"),
        ],
    }


def _causal_row(
    item="randomized-00", *, correct=True, strategy="regression_adjustment", trace=None
):
    return {
        "item_id": item,
        "seed": 0,
        "family": "randomized",
        "strategy": strategy,
        "correct": correct,
        "grounded": True,
        "citations_valid": True,
        "cited_tool_steps": [1],
        "stopped_reason": "final",
        "workflow_trace": trace
        if trace is not None
        else [
            _step(0, "describe_data"),
            _step(1, "balance_check"),
            _step(2, "regression_adjustment"),
            _step(3, "conclude"),
        ],
    }


def test_abtest_separates_workflow_completion_from_decision_correctness(tmp_path):
    run = tmp_path / "abtest"
    _write_run(run, "abtest", [_abtest_row(correct=False)])

    report = evaluate_workflow_scorecard([run])["runs"][0]

    assert report["workflow_completion_rate"] == 1.0
    assert report["decision_grader_pass_rate"] == 0.0
    assert report["end_to_end_success_rate"] == 0.0
    assert report["workflow_stages"]["preflight_before_preregistration"]["pass_rate"] == 1.0


def test_abtest_rejects_outcome_analysis_before_preregistration(tmp_path):
    run = tmp_path / "abtest"
    trace = [
        _step(0, "check_srm"),
        _step(1, "analyze_primary"),
        _step(2, "power_analysis"),
        _step(3, "freeze_plan"),
        _step(4, "check_guardrails"),
    ]
    _write_run(run, "abtest", [_abtest_row(trace=trace)])

    measured = evaluate_workflow_scorecard([run])["runs"][0]

    assert measured["workflow_completion_rate"] == 0.0
    assert measured["decision_grader_pass_rate"] == 1.0
    assert measured["end_to_end_success_rate"] == 0.0


@pytest.mark.parametrize(
    ("truth", "trace"),
    [
        (
            {"is_real_change": False, "is_expected": False, "is_data_issue": False},
            [_step(0, "test_change")],
        ),
        (
            {"is_real_change": False, "is_expected": False, "is_data_issue": True},
            [_step(0, "test_change"), _step(1, "check_completeness")],
        ),
        (
            {"is_real_change": False, "is_expected": True, "is_data_issue": False},
            [
                _step(0, "test_change"),
                _step(1, "check_completeness"),
                _step(2, "known_events"),
            ],
        ),
    ],
)
def test_rca_checks_only_the_stages_required_by_truth(tmp_path, truth, trace):
    run = tmp_path / "rca"
    _write_run(run, "rca", [_rca_row(truth=truth, trace=trace)])

    result = evaluate_workflow_scorecard([run])["runs"][0]

    assert result["workflow_completion_rate"] == 1.0
    assert result["decision_grader_pass_rate"] == 1.0
    assert result["end_to_end_success_rate"] == 1.0


def test_rca_requires_ordered_evidence_and_attribution_for_an_incident(tmp_path):
    run = tmp_path / "rca"
    trace = [
        _step(0, "test_change"),
        _step(1, "known_events"),
        _step(2, "check_completeness"),
        _step(3, "contributions"),
    ]
    _write_run(run, "rca", [_rca_row(trace=trace)])

    result = evaluate_workflow_scorecard([run])["runs"][0]

    assert result["workflow_completion_rate"] == 0.0
    assert result["workflow_stages"]["event_context_check"]["pass_rate"] == 0.0
    assert result["decision_grader_pass_rate"] == 1.0


def test_rca_allows_a_later_repeat_of_the_initial_test_after_context_checks(tmp_path):
    run = tmp_path / "rca"
    trace = [
        _step(0, "test_change"),
        _step(1, "check_completeness"),
        _step(2, "known_events"),
        _step(3, "test_change"),
        _step(4, "contributions"),
    ]
    _write_run(run, "rca", [_rca_row(trace=trace)])

    result = evaluate_workflow_scorecard([run])["runs"][0]

    assert result["workflow_completion_rate"] == 1.0


def test_causal_requires_description_first_grounded_estimate_and_valid_citations(tmp_path):
    run = tmp_path / "causal"
    row = _causal_row(
        trace=[
            _step(0, "balance_check"),
            _step(1, "describe_data"),
            _step(2, "regression_adjustment"),
            _step(3, "conclude"),
        ]
    )
    _write_run(run, "causal", [row])

    result = evaluate_workflow_scorecard([run])["runs"][0]

    assert result["workflow_completion_rate"] == 0.0
    assert result["workflow_stages"]["data_description_first"]["pass_rate"] == 0.0
    assert result["decision_grader_pass_rate"] == 1.0


@pytest.mark.parametrize(
    ("kind", "row", "first_tool"),
    [
        (
            "causal",
            _causal_row(
                trace=[
                    _step(0, "balance_check", success=False),
                    _step(1, "describe_data"),
                    _step(2, "regression_adjustment"),
                    _step(3, "conclude"),
                ]
            ),
            "data_description_first",
        ),
        (
            "rca",
            _rca_row(
                trace=[
                    _step(0, "known_events", success=False),
                    _step(1, "test_change"),
                    _step(2, "check_completeness"),
                    _step(3, "known_events"),
                    _step(4, "contributions"),
                ]
            ),
            "initial_change_test",
        ),
    ],
)
def test_failed_unrelated_call_before_required_first_stage_fails_workflow(
    tmp_path, kind, row, first_tool
):
    run = tmp_path / kind
    _write_run(run, kind, [row])

    result = evaluate_workflow_scorecard([run])["runs"][0]

    assert result["workflow_completion_rate"] == 0.0
    assert result["workflow_stages"][first_tool]["pass_rate"] == 0.0


def test_valid_causal_abstention_is_an_end_to_end_success(tmp_path):
    run = tmp_path / "causal"
    trace = [_step(0, "describe_data"), _step(1, "pretrend_test"), _step(2, "conclude")]
    row = _causal_row(strategy="abstain", trace=trace)
    row["grounded"] = None
    _write_run(run, "causal", [row])

    result = evaluate_workflow_scorecard([run])["runs"][0]

    assert result["workflow_completion_rate"] == 1.0
    assert result["end_to_end_success_rate"] == 1.0


def test_legacy_rows_keep_decision_score_but_mark_workflow_unavailable(tmp_path):
    run = tmp_path / "abtest"
    row = _abtest_row()
    del row["workflow_trace"]
    _write_run(run, "abtest", [row])

    result = evaluate_workflow_scorecard([run])["runs"][0]

    assert result["workflow_evidence_status"] == "unavailable"
    assert result["workflow_completion_rate"] is None
    assert result["decision_grader_pass_rate"] == 1.0
    assert result["end_to_end_success_rate"] is None


def test_incomplete_run_reports_artifact_coverage_without_mutating_input(tmp_path):
    run = tmp_path / "abtest"
    _write_run(run, "abtest", [_abtest_row()], n=2)
    original = (run / "results.jsonl").read_bytes()

    result = evaluate_workflow_scorecard([run])["runs"][0]

    assert result["status"] == "incomplete"
    assert result["missing_runs"] == 1
    assert result["artifact_coverage_rate"] == 0.5
    assert (run / "results.jsonl").read_bytes() == original


def test_scorecard_rejects_more_result_rows_than_configured(tmp_path):
    run = tmp_path / "abtest"
    _write_run(run, "abtest", [_abtest_row("clean_win-00"), _abtest_row("clean_win-01")], n=1)

    with pytest.raises(ValueError, match="more rows than the run config allows"):
        evaluate_workflow_scorecard([run])


def test_scorecard_cli_writes_json_and_markdown(tmp_path):
    run = tmp_path / "abtest"
    _write_run(run, "abtest", [_abtest_row()])
    json_out, markdown_out = tmp_path / "score.json", tmp_path / "score.md"

    result = CliRunner().invoke(
        app,
        [
            "workflow-scorecard",
            str(run),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(markdown_out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(json_out.read_text())["runs"][0]["workflow_completion_rate"] == 1.0
    rendered = markdown_out.read_text()
    assert "Decision grader pass" in rendered
    assert "preflight before preregistration" in rendered


def test_scorecard_output_must_not_be_written_inside_a_run_directory(tmp_path):
    run = tmp_path / "abtest"
    _write_run(run, "abtest", [_abtest_row()])
    output = run / "summary.json"

    with pytest.raises(ValueError, match="outside every run directory"):
        from dsal.workflow_scorecard import write_workflow_scorecard

        write_workflow_scorecard(evaluate_workflow_scorecard([run]), output, None, [run])
    assert not output.exists()


def test_markdown_escapes_html_in_untrusted_run_metadata(tmp_path):
    run = tmp_path / "unsafe"
    _write_run(
        run,
        "abtest",
        [_abtest_row()],
        name='<img src=x onerror="alert(1)">\r\n| injected | row |',
        model="[click](javascript:alert(1)) <script>alert(1)</script>",
    )

    rendered = render_workflow_scorecard_markdown(evaluate_workflow_scorecard([run]))

    assert "<img" not in rendered
    assert "<script>" not in rendered
    assert "&lt;img" in rendered
    assert "&lt;script&gt;" in rendered
    assert "\r" not in rendered
    assert "\n| injected | row |" not in rendered
    assert r"\[click\]" in rendered


def test_scorecard_rejects_a_torn_final_line_without_repairing_it(tmp_path):
    run = tmp_path / "abtest"
    _write_run(run, "abtest", [_abtest_row()])
    path = run / "results.jsonl"
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    original = path.read_bytes()

    with pytest.raises(ValueError, match="audit did not modify it"):
        evaluate_workflow_scorecard([run])
    assert path.read_bytes() == original
