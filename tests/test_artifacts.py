from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from dsal.artifacts import append_jsonl_result, atomic_write_text, read_jsonl_results


def test_read_jsonl_recovers_only_an_incomplete_final_record(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"item_id":"kept"}\n{"item_id":"torn"')

    assert read_jsonl_results(path) == [{"item_id": "kept"}]
    assert path.read_bytes() == b'{"item_id":"kept"}\n'


def test_read_jsonl_discards_even_valid_unterminated_final_record(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"item_id":"kept"}\n{"item_id":"maybe-complete"}')

    assert read_jsonl_results(path) == [{"item_id": "kept"}]
    assert path.read_bytes() == b'{"item_id":"kept"}\n'


def test_read_jsonl_removes_unterminated_whitespace_before_next_append(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"item_id":"kept"}\n   ')

    assert read_jsonl_results(path) == [{"item_id": "kept"}]
    append_jsonl_result(path, {"item_id": "next"})

    assert read_jsonl_results(path) == [{"item_id": "kept"}, {"item_id": "next"}]


def test_read_jsonl_rejects_corrupt_terminated_record_without_rewriting(
    tmp_path: Path,
) -> None:
    path = tmp_path / "results.jsonl"
    original = b'{"item_id":"kept"}\nnot-json\n'
    path.write_bytes(original)

    with pytest.raises(ValueError, match="line 2"):
        read_jsonl_results(path)
    assert path.read_bytes() == original


def test_read_jsonl_rejects_non_object_records(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text('["unexpected"]\n', encoding="utf-8")

    with pytest.raises(ValueError, match="must be an object"):
        read_jsonl_results(path)


def test_append_jsonl_result_writes_a_synced_complete_row(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "results.jsonl"
    sync_calls = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (sync_calls.append(fd), real_fsync(fd))[1])

    append_jsonl_result(path, {"item_id": "complete"})

    assert read_jsonl_results(path) == [{"item_id": "complete"}]
    assert len(sync_calls) == 1


def test_atomic_write_preserves_old_file_when_replace_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"state": "old"}), encoding="utf-8")

    def fail_replace(source: str, target: Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_text(path, json.dumps({"state": "new"}))

    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "old"}
    assert list(tmp_path.glob(".summary.json-*.tmp")) == []


def test_atomic_write_syncs_file_and_parent_directory(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "summary.json"
    sync_targets = []
    real_fsync = os.fsync

    def record_sync(fd: int) -> None:
        sync_targets.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", record_sync)
    atomic_write_text(path, json.dumps({"state": "complete"}))

    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "complete"}
    if os.name == "posix":
        assert sync_targets == [False, True]
    else:
        assert sync_targets == [False]
