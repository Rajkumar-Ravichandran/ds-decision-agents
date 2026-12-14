import pytest
from typer.testing import CliRunner

from dsal.abtest import evaluate as abtest_evaluate
from dsal.abtest.evaluate import run_abtest_eval
from dsal.causal.evaluate import run_causal_eval
from dsal.decide_cli import app
from dsal.rca.evaluate import run_rca_eval
from dsal.run_paths import run_directory, run_file, validate_run_name


@pytest.mark.parametrize("name", ["../outside", "/tmp/outside", r"..\outside", r"C:\outside", ".."])
def test_run_names_must_be_single_portable_directory_names(name):
    with pytest.raises(ValueError, match="single directory name"):
        validate_run_name(name)


def test_run_directory_rejects_a_symlinked_folder(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "alias").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="must not be a symlink"):
        run_directory(root, "alias")


def test_run_file_rejects_a_symlinked_artifact(tmp_path):
    run_dir = tmp_path / "runs" / "safe"
    run_dir.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text("marker")
    (run_dir / "summary.json").symlink_to(outside)

    with pytest.raises(ValueError, match="must not be a symlink"):
        run_file(run_dir, "summary.json")


@pytest.mark.parametrize("name", ["../outside", "/tmp/outside", r"..\outside"])
def test_all_evaluators_reject_path_traversal_before_writing(name, tmp_path, monkeypatch):
    monkeypatch.setattr(abtest_evaluate, "RUNS_DIR", tmp_path / "abtest-runs")

    with pytest.raises(ValueError, match="single directory name"):
        run_abtest_eval(name, model="rules", n_scenarios=0)
    with pytest.raises(ValueError, match="single directory name"):
        run_causal_eval(
            name, model="baseline:design_rules", n_scenarios=0, runs_dir=tmp_path / "causal-runs"
        )
    with pytest.raises(ValueError, match="single directory name"):
        run_rca_eval(
            name, model="unused", mode="baseline", n_scenarios=0, runs_dir=tmp_path / "rca-runs"
        )

    assert not (tmp_path / "outside").exists()
    assert not (tmp_path / "abtest-runs").exists()
    assert not (tmp_path / "causal-runs").exists()
    assert not (tmp_path / "rca-runs").exists()


@pytest.mark.parametrize("command", ["abtest", "causal", "rca"])
def test_cli_rejects_path_traversal_run_names(command):
    result = CliRunner().invoke(app, [command, "--name", "../outside"])

    assert result.exit_code == 2
    assert "single directory name" in result.output


def test_abtest_does_not_overwrite_a_symlinked_artifact(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    run_dir = runs / "safe-run"
    run_dir.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text("keep this")
    (run_dir / "summary.json").symlink_to(outside)
    monkeypatch.setattr(abtest_evaluate, "RUNS_DIR", runs)

    with pytest.raises(ValueError, match="must not be a symlink"):
        run_abtest_eval("safe-run", model="rules", n_scenarios=0)

    assert outside.read_text() == "keep this"
    assert not (run_dir / "config.json").exists()
