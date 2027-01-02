import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dsal.decide_cli import app
from dsal.workflow_scorecard import (
    compare_workflow_runs,
    evaluate_workflow_scorecard,
    render_workflow_comparison_markdown,
    render_workflow_scorecard_markdown,
    write_workflow_comparison,
)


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
        "truth": "ship",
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


def _write_paired_runs(
    base: Path, *, candidate_correct_count: int = 8, candidate_config: dict | None = None
):
    base.mkdir(parents=True, exist_ok=True)
    baseline_dir, candidate_dir = base / "baseline", base / "candidate"
    baseline_rows = []
    candidate_rows = []
    for task in range(12):
        for seed in (0, 1):
            baseline_row = _abtest_row(f"task-{task:02d}", correct=task < 6)
            candidate_row = _abtest_row(f"task-{task:02d}", correct=task < candidate_correct_count)
            baseline_row["seed"] = seed
            candidate_row["seed"] = seed
            baseline_rows.append(baseline_row)
            candidate_rows.append(candidate_row)
    shared = {"seeds": [0, 1], "source_fingerprint": "a" * 64, "prompt_style": "base"}
    _write_run(baseline_dir, "abtest", baseline_rows, n=12, **shared)
    run_config = {**shared, **(candidate_config or {})}
    _write_run(candidate_dir, "abtest", candidate_rows, n=12, **run_config)
    return baseline_dir, candidate_dir, baseline_rows, candidate_rows


def test_paired_workflow_comparison_uses_task_clusters_and_reports_stage_differences(tmp_path):
    baseline, candidate, _, _ = _write_paired_runs(tmp_path)

    report = compare_workflow_runs(baseline, candidate, bootstrap_replicates=500, bootstrap_seed=7)

    decision = report["metrics"]["decision_correct"]
    assert (
        report["design"]["bootstrap_unit"]
        == "task cluster; paired model seeds averaged within task"
    )
    assert decision["task_clusters"] == 12
    assert decision["paired_task_seed_rows"] == 24
    assert decision["baseline_rate"] == 0.5
    assert decision["candidate_rate"] == round(8 / 12, 4)
    assert decision["difference_percentage_points"] == 16.67
    assert decision["interval_95_percentage_points"][0] <= decision["difference_percentage_points"]
    assert report["metrics"]["workflow_complete"]["difference_percentage_points"] == 0
    assert "preflight_before_preregistration" in report["workflow_stages"]
    assert "task-00" not in json.dumps(report)


def test_workflow_comparison_requires_same_source_design_and_task_pairs(tmp_path):
    baseline, candidate, _, _ = _write_paired_runs(tmp_path / "fingerprint")
    candidate_config = json.loads((candidate / "config.json").read_text())
    candidate_config["source_fingerprint"] = "b" * 64
    (candidate / "config.json").write_text(json.dumps(candidate_config) + "\n")
    with pytest.raises(ValueError, match="source fingerprints differ"):
        compare_workflow_runs(baseline, candidate)

    other_base = tmp_path / "task-mismatch"
    baseline, candidate, _, candidate_rows = _write_paired_runs(other_base)
    candidate_rows[0]["scenario_id"] = "other-task"
    (candidate / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in candidate_rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="task/seed pairs differ"):
        compare_workflow_runs(baseline, candidate)

    other_base = tmp_path / "truth-mismatch"
    baseline, candidate, _, candidate_rows = _write_paired_runs(other_base)
    candidate_rows[0]["truth"] = "hold"
    (candidate / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in candidate_rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="task truth differs"):
        compare_workflow_runs(baseline, candidate)


def test_workflow_comparison_rejects_incomplete_or_untraced_runs(tmp_path):
    baseline, candidate, _, candidate_rows = _write_paired_runs(tmp_path)
    candidate_rows.pop()
    (candidate / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in candidate_rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="candidate run is incomplete"):
        compare_workflow_runs(baseline, candidate)

    other_base = tmp_path / "untraced"
    baseline, candidate, _, candidate_rows = _write_paired_runs(other_base)
    for row in candidate_rows:
        row.pop("workflow_trace")
    (candidate / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in candidate_rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing workflow traces"):
        compare_workflow_runs(baseline, candidate)


def test_workflow_comparison_cli_writes_reports_safely(tmp_path):
    baseline, candidate, _, _ = _write_paired_runs(tmp_path / "runs")
    json_out, markdown_out = (
        tmp_path / "out" / "comparison.json",
        tmp_path / "out" / "comparison.md",
    )

    result = CliRunner().invoke(
        app,
        [
            "workflow-compare",
            str(baseline),
            str(candidate),
            "--bootstrap-replicates",
            "200",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(markdown_out),
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["metrics"]["decision_correct"]["difference_percentage_points"] == 16.67
    assert "Decision agent workflow comparison" in markdown_out.read_text(encoding="utf-8")

    protected = baseline / "comparison.json"
    with pytest.raises(ValueError, match="outside both run directories"):
        write_workflow_comparison(report, protected, None, [baseline, candidate])
    assert not protected.exists()


def test_workflow_comparison_markdown_escapes_untrusted_run_names(tmp_path):
    baseline, candidate, _, _ = _write_paired_runs(
        tmp_path,
        candidate_config={"name": "<img src=x> | candidate"},
    )

    rendered = render_workflow_comparison_markdown(compare_workflow_runs(baseline, candidate))

    assert "<img" not in rendered
    assert "&lt;img" in rendered
    assert r"\| candidate" in rendered


def test_synthetic_workflow_comparison_example_is_runnable():
    root = Path(__file__).parents[1] / "examples" / "workflow-comparison-demo"

    report = compare_workflow_runs(root / "baseline", root / "candidate", bootstrap_replicates=200)

    assert report["metrics"]["decision_correct"]["difference_percentage_points"] == 16.67
    assert report["metrics"]["workflow_complete"]["difference_percentage_points"] == 0


def test_workflow_comparison_marks_single_task_stage_uncertainty_unavailable(tmp_path):
    baseline_dir, candidate_dir = tmp_path / "baseline", tmp_path / "candidate"
    baseline_rows, candidate_rows = [], []
    for task in range(12):
        truth = {
            "is_real_change": task == 0,
            "is_expected": False,
            "is_data_issue": False,
            "root_causes": [],
        }
        trace = [_step(0, "test_change")]
        if task == 0:
            trace.extend(
                [
                    _step(1, "check_completeness"),
                    _step(2, "known_events"),
                    _step(3, "contributions"),
                ]
            )
        for seed in (0, 1):
            before = _rca_row(f"case-{task:02d}", truth=truth, trace=trace)
            after = _rca_row(f"case-{task:02d}", truth=truth, trace=trace)
            before["seed"] = after["seed"] = seed
            baseline_rows.append(before)
            candidate_rows.append(after)
    config = {"seeds": [0, 1], "source_fingerprint": "c" * 64}
    _write_run(baseline_dir, "rca", baseline_rows, n=12, **config)
    _write_run(candidate_dir, "rca", candidate_rows, n=12, **config)

    report = compare_workflow_runs(baseline_dir, candidate_dir, bootstrap_replicates=200)

    attribution = report["workflow_stages"]["cause_attribution_after_context"]
    assert attribution["task_clusters"] == 1
    assert attribution["interval_95_percentage_points"] is None
    assert attribution["uncertainty_status"] == "not_available_fewer_than_two_task_clusters"
