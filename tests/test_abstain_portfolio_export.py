"""Tests for portfolio abstain gate export."""

from dsal.abstain_portfolio_export import build_abstain_gate_report, false_success_count


def test_false_success_count() -> None:
    rows = [
        {"abstained": True, "should_abstain": True},
        {"abstained": False, "should_abstain": True},
        {"abstained": False, "should_abstain": False},
    ]
    assert false_success_count(rows) == 1


def test_gate_passes_when_no_false_success() -> None:
    rows = [
        {"abstained": True, "should_abstain": True},
        {"abstained": False, "should_abstain": False},
    ]
    report = build_abstain_gate_report(rows, report_id="demo-v1")
    assert report["gate"]["status"] == "pass"
    assert report["false_successes"] == 0
    assert report["abstention_recall"] == 1.0


def test_gate_fails_on_false_success() -> None:
    rows = [{"abstained": False, "should_abstain": True}]
    report = build_abstain_gate_report(rows, report_id="demo-v2")
    assert report["gate"]["status"] == "fail"
    assert report["false_successes"] == 1
