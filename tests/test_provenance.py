from __future__ import annotations

from dsal.provenance import source_fingerprint


def test_source_fingerprint_covers_local_code_lockfiles_and_editable_core(tmp_path):
    root = tmp_path / "ds-decision-agents"
    local_package = root / "src" / "dsal"
    core_root = tmp_path / "ds-agent-core"
    core_package = core_root / "src" / "dsal"
    local_package.mkdir(parents=True)
    core_package.mkdir(parents=True)
    (local_package / "agent.py").write_text("LOCAL = 1\n", encoding="utf-8")
    (core_package / "loop.py").write_text("CORE = 1\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (root / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (core_root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")

    original = source_fingerprint(root)

    assert len(original) == 64
    assert source_fingerprint(root) == original
    (local_package / "__pycache__").mkdir()
    (local_package / "__pycache__" / "ignored.pyc").write_bytes(b"cache")
    assert source_fingerprint(root) == original

    (core_package / "loop.py").write_text("CORE = 2\n", encoding="utf-8")
    assert source_fingerprint(root) != original
