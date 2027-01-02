from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from dsal.decide_cli import app

SKILL_PATH = Path(__file__).parents[1] / ".agents" / "skills" / "ds-decision-analyst" / "SKILL.md"


def _skill() -> tuple[dict, str]:
    content = SKILL_PATH.read_text(encoding="utf-8")
    frontmatter, body = content.split("---", maxsplit=2)[1:]
    return yaml.safe_load(frontmatter), body


def test_skill_uses_valid_metadata_and_matches_directory() -> None:
    metadata, _ = _skill()

    assert metadata["name"] == SKILL_PATH.parent.name
    assert 1 <= len(metadata["name"]) <= 64
    assert metadata["description"].strip()
    assert len(metadata["description"]) <= 1024


def test_skill_routes_only_to_existing_commands() -> None:
    _, body = _skill()
    help_text = CliRunner().invoke(app, ["--help"]).output

    for command in (
        "practice-causal",
        "abtest",
        "abtest-plan",
        "causal",
        "rca",
        "seal-run",
        "verify-run",
    ):
        assert f"decide {command}" in body
        assert command in help_text


def test_skill_separates_synthetic_results_from_real_decisions() -> None:
    _, body = _skill()

    assert "synthetic" in body.lower()
    assert "real data" in body.lower()
    assert "Do not describe it as a causal conclusion" in body
    assert "Do not start an LLM run" in body


def test_skill_socratic_practice_waits_and_adapts_before_explaining() -> None:
    _, body = _skill()

    assert "Wait for the learner's answer" in body
    assert "Use the answer to choose the next question" in body
    assert "give one small hint" in body
    assert "Do not reveal the case conclusion before the learner has made an attempt" in body
    assert "ask the learner to summarize the lesson" in body
