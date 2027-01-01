from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dsal.decide_cli import app
from dsal.run_integrity import seal_run, verify_run

ROOT = Path(__file__).resolve().parents[1]


def _completed_run(tmp_path):
    run_dir = tmp_path / "completed-run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(
        '{"source_fingerprint":"' + "a" * 64 + '","private_note":"do not copy"}\n',
        encoding="utf-8",
    )
    (run_dir / "results.jsonl").write_text('{"score":0.75}\n', encoding="utf-8")
    (run_dir / "summary.json").write_text('{"accuracy":0.75}\n', encoding="utf-8")
    (run_dir / "events.jsonl").write_text('{"event":"model call"}\n', encoding="utf-8")
    return run_dir


def test_seal_and_verify_standard_run_artifacts_without_copying_contents(tmp_path):
    run_dir = _completed_run(tmp_path)

    result = seal_run(run_dir)
    manifest_text = (run_dir / "manifest.json").read_text(encoding="utf-8")

    assert result == {"status": "sealed", "manifest": "manifest.json", "artifact_count": 4}
    assert verify_run(run_dir) == {"status": "pass", "files_checked": 4, "issues": []}
    assert "do not copy" not in manifest_text
    assert "model call" not in manifest_text
    with pytest.raises(ValueError, match="already has a manifest"):
        seal_run(run_dir)


def test_checked_in_synthetic_example_is_sealed_and_verifies():
    assert verify_run(ROOT / "examples" / "run-integrity-demo") == {
        "status": "pass",
        "files_checked": 4,
        "issues": [],
    }


def test_verify_reports_changed_missing_and_unlisted_files_by_name_only(tmp_path):
    run_dir = _completed_run(tmp_path)
    seal_run(run_dir)
    (run_dir / "results.jsonl").write_text('{"score":0.10}\n', encoding="utf-8")
    (run_dir / "events.jsonl").unlink()
    (run_dir / "review.json").write_text('{"private":"do not print"}\n', encoding="utf-8")

    result = verify_run(run_dir)

    assert result["status"] == "fail"
    assert result["issues"] == [
        {"file": "events.jsonl", "reason": "missing_file"},
        {"file": "results.jsonl", "reason": "digest_mismatch"},
    ]
    assert "do not print" not in json.dumps(result)


def test_verify_rejects_a_new_standard_artifact_not_in_the_manifest(tmp_path):
    run_dir = _completed_run(tmp_path)
    (run_dir / "events.jsonl").unlink()
    seal_run(run_dir)
    (run_dir / "events.jsonl").write_text("{}\n", encoding="utf-8")

    assert verify_run(run_dir)["issues"] == [{"file": "events.jsonl", "reason": "not_in_manifest"}]


def test_seal_rejects_incomplete_runs_and_symlinked_artifacts(tmp_path):
    run_dir = _completed_run(tmp_path)
    (run_dir / "summary.json").unlink()
    with pytest.raises(ValueError, match="missing required artifacts: summary.json"):
        seal_run(run_dir)

    run_dir = tmp_path / "symlinked-run"
    run_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}\n", encoding="utf-8")
    (run_dir / "config.json").symlink_to(outside)
    (run_dir / "results.jsonl").write_text("{}\n", encoding="utf-8")
    (run_dir / "summary.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not be a symlink"):
        seal_run(run_dir)
    assert outside.read_text(encoding="utf-8") == "{}\n"


def test_verify_rejects_unsupported_manifest_paths(tmp_path):
    run_dir = _completed_run(tmp_path)
    seal_run(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][0]["name"] = "../../outside.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported or duplicate artifact name"):
        verify_run(run_dir)


def test_cli_seals_and_returns_failure_after_an_artifact_changes(tmp_path):
    run_dir = _completed_run(tmp_path)
    runner = CliRunner()

    sealed = runner.invoke(app, ["seal-run", "--run-dir", str(run_dir)])
    verified = runner.invoke(app, ["verify-run", "--run-dir", str(run_dir)])
    assert sealed.exit_code == 0
    assert verified.exit_code == 0

    (run_dir / "summary.json").write_text('{"accuracy":0.1}\n', encoding="utf-8")
    changed = runner.invoke(app, ["verify-run", "--run-dir", str(run_dir)])
    assert changed.exit_code == 1
    assert '"file": "summary.json"' in changed.output
