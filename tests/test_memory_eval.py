from __future__ import annotations

import hashlib
import io
import json
import math

import pytest
from typer.testing import CliRunner

from dsal import decide_cli, memory_eval
from dsal.decide_cli import app
from dsal.memory_eval import evaluate_memory_file, evaluate_memory_predictions


def _row(
    case_id: str,
    *,
    outcome: int = 1,
    before: float = 0.5,
    after: float = 0.9,
    effect: str = "support",
    network: str = "opinion",
    system: str = "memory-v1",
) -> dict:
    return {
        "system": system,
        "case_id": case_id,
        "belief_id": f"belief-{case_id}",
        "network_type": network,
        "outcome": outcome,
        "confidence_before": before,
        "confidence_after": after,
        "evidence_effect": effect,
    }


def test_scores_calibration_and_directional_updates_with_exact_values():
    rows = [
        _row("positive", outcome=1, before=0.5, after=0.9, effect="support"),
        _row("negative", outcome=0, before=0.5, after=0.1, effect="contradict"),
    ]

    result = evaluate_memory_predictions(rows, bootstrap_replicates=100)
    metrics = result["systems"]["memory-v1"]

    assert metrics["brier_before"] == pytest.approx(0.25)
    assert metrics["brier_after"] == pytest.approx(0.01)
    assert metrics["brier_improvement"] == pytest.approx(0.24)
    assert metrics["log_loss_after"] == pytest.approx(-math.log(0.9))
    assert metrics["directional_update_rate"] == 1.0
    assert metrics["bootstrap_95_ci"]["brier_improvement_95"] == pytest.approx([0.24, 0.24])


def test_reports_neutral_confidence_changes_and_network_strata():
    rows = [
        _row("support", outcome=1, before=0.5, after=0.8, effect="support", network="world"),
        _row(
            "no-evidence",
            outcome=1,
            before=0.5,
            after=0.7,
            effect="neutral",
            network="mental_model",
        ),
    ]

    metrics = evaluate_memory_predictions(rows, bootstrap_replicates=100)["systems"]["memory-v1"]

    assert metrics["neutral_change_rate"] == 1.0
    assert metrics["n_neutral_updates"] == 1
    assert set(metrics["by_network_type"]) == {"mental_model", "world"}


def test_rejects_boolean_confidence_and_outcome():
    bad_confidence = _row("bad-confidence")
    bad_confidence["confidence_after"] = True
    with pytest.raises(ValueError, match="confidence_after must be finite numeric"):
        evaluate_memory_predictions([bad_confidence])

    bad_outcome = _row("bad-outcome")
    bad_outcome["outcome"] = True
    with pytest.raises(ValueError, match="outcome must be integer 0 or 1"):
        evaluate_memory_predictions([bad_outcome])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"confidence_after": 1.1}, "between 0 and 1"),
        ({"confidence_after": float("nan")}, "finite numeric"),
        ({"confidence_after": 10**400}, "finite numeric"),
        ({"evidence_effect": []}, "evidence_effect must be one of"),
        ({"outcome": 2}, "outcome must be integer 0 or 1"),
    ],
)
def test_rejects_invalid_prediction_values(change, message):
    row = _row("invalid")
    row.update(change)
    with pytest.raises(ValueError, match=message):
        evaluate_memory_predictions([row])


def test_rejects_duplicate_system_case_belief_rows():
    with pytest.raises(ValueError, match="duplicates system/case/belief"):
        evaluate_memory_predictions([_row("same"), _row("same")])


def test_bootstrap_is_case_clustered_and_reproducible():
    rows = [
        _row("case-1", outcome=1, before=0.5, after=0.9, effect="support"),
        _row("case-1", outcome=1, before=0.5, after=0.8, effect="support", system="memory-v2"),
        _row("case-2", outcome=0, before=0.5, after=0.1, effect="contradict"),
        _row("case-2", outcome=0, before=0.5, after=0.2, effect="contradict", system="memory-v2"),
    ]

    first = evaluate_memory_predictions(rows, bootstrap_replicates=100, seed=91)
    second = evaluate_memory_predictions(rows, bootstrap_replicates=100, seed=91)

    assert first == second
    assert first["systems"]["memory-v1"]["bootstrap_95_ci"]["brier_improvement_95"] == [
        0.24,
        0.24,
    ]
    comparison = first["paired_system_comparisons"][0]
    assert comparison["system_a_minus_b"]["brier_after_delta"] == pytest.approx(-0.03)
    assert comparison["bootstrap_95_ci"]["brier_after_delta_95"] == pytest.approx([-0.03, -0.03])


def test_paired_comparison_rejects_different_gold_labels():
    rows = [
        _row("shared", outcome=1, system="memory-a"),
        _row("shared", outcome=0, effect="contradict", system="memory-b"),
    ]

    with pytest.raises(ValueError, match="disagree on labels"):
        evaluate_memory_predictions(rows, bootstrap_replicates=100)


def test_single_case_has_no_cluster_bootstrap_interval():
    metrics = evaluate_memory_predictions([_row("only")], bootstrap_replicates=100)["systems"][
        "memory-v1"
    ]

    assert metrics["bootstrap_95_ci"]["brier_improvement_95"] is None


def test_loads_jsonl_and_rejects_symlink(tmp_path):
    path = tmp_path / "predictions.jsonl"
    content = (json.dumps(_row("case")) + "\n").encode("utf-8")
    path.write_bytes(content)
    report = evaluate_memory_file(path, bootstrap_replicates=100)
    assert report["systems"]["memory-v1"]["n_beliefs"] == 1
    assert report["input"] == {
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "rows": 1,
    }

    link = tmp_path / "link.jsonl"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="not a symlink"):
        evaluate_memory_file(link, bootstrap_replicates=100)


def test_rejects_non_utf8_input_file(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(ValueError, match="must be UTF-8"):
        evaluate_memory_file(path, bootstrap_replicates=100)


def test_cli_writes_machine_readable_report(tmp_path):
    source = tmp_path / "predictions.jsonl"
    output = tmp_path / "nested" / "metrics.json"
    source.write_text(json.dumps(_row("case")) + "\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "memory-calibration",
            "--input",
            str(source),
            "--bootstrap-replicates",
            "100",
            "--out",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["systems"]["memory-v1"]["n_beliefs"] == 1


def test_cli_preserves_existing_report_when_atomic_write_fails(tmp_path, monkeypatch):
    source = tmp_path / "predictions.jsonl"
    output = tmp_path / "metrics.json"
    original = '{"previous": true}\n'
    source.write_text(json.dumps(_row("case")) + "\n", encoding="utf-8")
    output.write_text(original, encoding="utf-8")

    def fail_write(_target, _contents):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(decide_cli, "atomic_write_text", fail_write)
    result = CliRunner().invoke(
        app,
        [
            "memory-calibration",
            "--input",
            str(source),
            "--bootstrap-replicates",
            "100",
            "--out",
            str(output),
        ],
    )

    assert result.exit_code != 0
    assert "simulated disk failure" in result.output
    assert output.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "kwargs", [{"bins": 1}, {"bins": 2.5}, {"bootstrap_replicates": 99}, {"seed": -1}]
)
def test_rejects_invalid_evaluation_configuration(kwargs):
    with pytest.raises(ValueError):
        evaluate_memory_predictions([_row("case")], **kwargs)


def test_memory_prediction_file_read_stops_at_size_limit(tmp_path, monkeypatch):
    path = tmp_path / "oversized.jsonl"
    path.write_bytes(b"placeholder")
    reads = []

    class RecordingReader(io.BytesIO):
        def read(self, size=-1):
            reads.append(size)
            return super().read(size)

    monkeypatch.setattr(memory_eval, "_MAX_INPUT_BYTES", 8)
    monkeypatch.setattr(
        memory_eval.Path, "open", lambda *_args, **_kwargs: RecordingReader(b"x" * 9)
    )

    with pytest.raises(ValueError, match="above the 64 MiB limit"):
        memory_eval._read_memory_prediction_bytes(path)

    assert reads == [9]
