import json

import pytest
from typer.testing import CliRunner

import dsal.paths
from dsal.decide_cli import app
from dsal.report import report


def test_report_renders_requested_run(tmp_path):
    run_dir = tmp_path / "abtest-baseline"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "n_items": 2,
                "accuracy": {"value": 0.5},
                "ci95_items": [0.25, 0.75],
                "false_ship_rate": {"value": 0.0},
                "mean_steps": 3,
            }
        )
    )

    result = report(["abtest-baseline"], runs_dir=tmp_path)

    assert "abtest-baseline" in result
    assert "50.0" in result


def test_report_rejects_requested_run_without_summary(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing summary.json.*'missing-run'"):
        report(["missing-run"], runs_dir=tmp_path)


def test_report_lists_all_missing_runs_before_rendering(tmp_path):
    with pytest.raises(FileNotFoundError, match="'missing-a', 'missing-b'"):
        report(["missing-a", "missing-b"], runs_dir=tmp_path)


def test_report_rejects_a_run_name_that_traverses_outside_the_runs_folder(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "summary.json").write_text(
        json.dumps(
            {
                "n_items": 1,
                "exact_match": {"value": 0.5},
                "exact_match_ci95": [0.1, 0.9],
                "precision": 0.4,
                "recall": 0.6,
                "false_incident_rate": {"value": 0.2},
            }
        )
    )

    with pytest.raises(ValueError, match="single directory name"):
        report(["../outside"], runs_dir=runs)


def test_report_rejects_symlinked_summary_file(tmp_path):
    runs = tmp_path / "runs"
    run_dir = runs / "safe-run"
    run_dir.mkdir(parents=True)
    outside_summary = tmp_path / "outside-summary.json"
    outside_summary.write_text("{}")
    (run_dir / "summary.json").symlink_to(outside_summary)

    with pytest.raises(ValueError, match="must not be a symlink"):
        report(["safe-run"], runs_dir=runs)


def test_report_cli_shows_missing_runs_as_a_parameter_error(monkeypatch, tmp_path):
    monkeypatch.setattr(dsal.paths, "RUNS_DIR", tmp_path)

    result = CliRunner().invoke(app, ["report", "missing-run"])

    assert result.exit_code == 2
    assert "Missing summary.json" in result.output
    assert "missing-run" in result.output


def test_report_cli_rejects_path_traversal_as_a_parameter_error(monkeypatch, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "summary.json").write_text("{}")
    monkeypatch.setattr(dsal.paths, "RUNS_DIR", runs)

    result = CliRunner().invoke(app, ["report", "../outside"])

    assert result.exit_code == 2
    assert "single directory name" in result.output
