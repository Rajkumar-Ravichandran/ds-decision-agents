"""PORTFOLIO_EVALS stays aligned with TraceBench portable-discover smoke count."""

from __future__ import annotations

from pathlib import Path

# TraceBench: tests/test_portfolio_discover_smoke.EXPECTED_DISCOVER_IMPORTERS
EXPECTED_PORTABLE_DISCOVER_IMPORTERS = 141

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO_EVALS = ROOT / "docs" / "PORTFOLIO_EVALS.md"


def test_portfolio_evals_portable_importer_count() -> None:
    text = PORTFOLIO_EVALS.read_text(encoding="utf-8")
    assert f"**{EXPECTED_PORTABLE_DISCOVER_IMPORTERS}**" in text
    assert "**20**" not in text