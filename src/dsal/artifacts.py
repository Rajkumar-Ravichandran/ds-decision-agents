"""Durable helpers for resumable evaluation artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def read_jsonl_results(path: Path) -> list[dict[str, Any]]:
    """Read JSONL rows and remove only an incomplete final record after a crash."""
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with path.open("rb") as source:
        line_number = 0
        while True:
            offset = source.tell()
            raw_line = source.readline()
            if not raw_line:
                break
            line_number += 1
            terminated = raw_line.endswith(b"\n")
            if not terminated:
                with path.open("r+b") as repair:
                    repair.truncate(offset)
                    repair.flush()
                    os.fsync(repair.fileno())
                break
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid JSONL record in {path} at line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL record in {path} at line {line_number} must be an object")
            rows.append(row)
    return rows


def append_jsonl_result(path: Path, row: dict[str, Any]) -> None:
    """Append and sync one result row so a completed record survives a crash."""
    line = json.dumps(row, default=str) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_text(path: Path, contents: str) -> None:
    """Replace a text artifact only after its complete contents reach disk."""
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        if os.name == "posix":
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
