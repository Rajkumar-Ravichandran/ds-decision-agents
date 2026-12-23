"""ABSTAIN_COMPOSE.md tracks hub manifest + portfolio verifier crosswalk."""

from __future__ import annotations

from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "integrations" / "ABSTAIN_COMPOSE.md"


def test_abstain_compose_doc_hub_manifest() -> None:
    text = DOC.read_text(encoding="utf-8")
    assert "ds-abstain-portable" in text
    assert "summary-sketch.json" in text
    assert "portfolio_goal_verify.sh" in text
    assert "compose_abstain_discover_stack.py" in text