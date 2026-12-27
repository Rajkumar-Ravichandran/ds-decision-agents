from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_repository_has_no_github_actions_workflows() -> None:
    workflow_dir = ROOT / ".github" / "workflows"
    workflows = [*workflow_dir.glob("*.yml"), *workflow_dir.glob("*.yaml")]
    assert workflows == []
