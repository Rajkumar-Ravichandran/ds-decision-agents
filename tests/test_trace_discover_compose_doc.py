"""TRACE_DISCOVER_COMPOSE documents ResolveLab + abstain pairing."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "integrations" / "TRACE_DISCOVER_COMPOSE.md"


def test_trace_discover_compose_mentions_resolvelab() -> None:
    text = DOC.read_text(encoding="utf-8")
    assert "resolvelab-discover-import" in text
    assert "false_success" in text
    assert "RESOLVELAB_DISCOVER" in text
    assert "tracely-discover-import" in text
    assert "TRACELY_DISCOVER" in text
    assert "evalview-discover-import" in text
    assert "EVALVIEW" in text
    assert "DISCOVER_COMPOSE_CATALOG" in text
    assert "DISCOVER_SHIP_COMPOSE" in text
    assert "portfolio_goal_verify.sh" in text
    assert "tracerecheck-discover-import" in text
    assert "**44** sketch manifest" in text
