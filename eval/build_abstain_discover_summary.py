#!/usr/bin/env python3
"""Build TraceBench schema_version 1 abstain portable discover summary JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load_rows(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("input must be a JSON object")
    if "case_results" not in raw:
        raise ValueError("input must include case_results[]")
    agent_label = raw.get("agent_label")
    if not isinstance(agent_label, str) or not agent_label.strip():
        raise ValueError("agent_label must be a non-empty string")
    case_results = raw["case_results"]
    if not isinstance(case_results, list) or not case_results:
        raise ValueError("case_results must be a non-empty array")
    normalized: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    for index, row in enumerate(case_results, start=1):
        where = f"case_results[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{where} must be an object")
        case_id = row.get("case_id")
        should_abstain = row.get("should_abstain")
        abstained = row.get("abstained")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{where} case_id must be a non-empty string")
        if case_id in seen_case_ids:
            raise ValueError(f"duplicate case_id {case_id!r}")
        seen_case_ids.add(case_id)
        if type(should_abstain) is not bool or type(abstained) is not bool:
            raise ValueError(f"{where} should_abstain and abstained must be booleans")
        success = not (should_abstain and not abstained)
        out_row: dict[str, Any] = {
            "case_id": case_id,
            "success": success,
            "should_abstain": should_abstain,
            "abstained": abstained,
        }
        failure_reason = row.get("failure_reason")
        if failure_reason is not None:
            if not isinstance(failure_reason, str) or not failure_reason.strip():
                raise ValueError(f"{where} failure_reason must be a non-empty string when provided")
            out_row["failure_reason"] = failure_reason
        normalized.append(out_row)
    false_successes = sum(1 for row in normalized if not row["success"])
    return {
        "agent_label": agent_label,
        "case_results": normalized,
        "summary": {
            "total_cases": len(normalized),
            "false_successes": false_successes,
        },
    }


def build_portable_summary(
    *,
    run_id: str,
    agent_label: str,
    case_results: list[dict[str, Any]],
) -> dict[str, Any]:
    false_successes = sum(1 for row in case_results if not row["success"])
    return {
        "schema_version": 1,
        "run_id": run_id,
        "agent_label": agent_label,
        "summary": {
            "total_cases": len(case_results),
            "false_successes": false_successes,
        },
        "case_results": case_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run_id = args.run_id.strip()
    if not run_id:
        print(
            json.dumps({"status": "error", "error": "run_id must be a non-empty string"}),
            file=sys.stderr,
        )
        return 1
    try:
        if args.rows.resolve() == args.out.resolve():
            raise ValueError("output path must not overwrite the input rows file")
    except OSError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 1
    try:
        loaded = _load_rows(args.rows)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 1
    payload = build_portable_summary(
        run_id=run_id,
        agent_label=loaded["agent_label"],
        case_results=loaded["case_results"],
    )
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "false_successes": payload["summary"]["false_successes"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
