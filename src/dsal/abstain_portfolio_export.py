"""Portfolio abstain gate report (aligns with TraceBench evidence-ledgers false_success).

When identification is not supported, agents should abstain. Counting answers where
`should_abstain` but the model did not abstain mirrors evidence-ledgers false-success.
"""

from __future__ import annotations

from typing import Any


def _validate_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("rows must be a non-empty list")
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"row {index} must be an object")
        for key in ("abstained", "should_abstain"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"row {index} {key} must be a boolean")


def false_success_count(rows: list[dict[str, Any]]) -> int:
    """Answers that should abstain but did not (portfolio false-success analogue)."""
    _validate_rows(rows)
    return sum(1 for row in rows if row["should_abstain"] and not row["abstained"])


def build_abstain_gate_report(
    rows: list[dict[str, Any]],
    *,
    report_id: str,
) -> dict[str, Any]:
    _validate_rows(rows)
    if not isinstance(report_id, str) or not report_id.strip():
        raise ValueError("report_id must be a non-empty string")
    false_successes = false_success_count(rows)
    should_abstain = sum(1 for row in rows if row["should_abstain"])
    abstained_when_should = sum(
        1 for row in rows if row["should_abstain"] and row["abstained"]
    )
    recall = abstained_when_should / should_abstain if should_abstain else None
    return {
        "schema_version": 1,
        "producer": "dsal.abstain-portfolio-export",
        "report_id": report_id.strip(),
        "cases": len(rows),
        "underlying_should_abstain": should_abstain,
        "false_successes": false_successes,
        "false_success_rate": (
            false_successes / should_abstain if should_abstain else None
        ),
        "abstention_recall": recall,
        "gate": {
            "status": "pass" if false_successes == 0 else "fail",
            "false_successes": false_successes,
        },
        "compose": {
            "tracebench_evidence_ledgers": (
                "Same gate name as evidence-ledger-score false_successes on GUI trajectories."
            ),
        },
    }