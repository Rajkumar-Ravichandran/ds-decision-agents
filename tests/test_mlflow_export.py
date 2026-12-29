from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest


class FakeRun:
    def __init__(self, client: FakeMLflow, run_name: str) -> None:
        self.client = client
        self.run_name = run_name

    def __enter__(self) -> FakeRun:
        self.client.run_names.append(self.run_name)
        return self

    def __exit__(self, *_: object) -> None:
        return None

    @property
    def info(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(run_id=f"mlflow-{self.run_name}")


class FakeMLflow(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("mlflow")
        self.tracking_uri: str | None = None
        self.tracking_uri_calls: list[str] = []
        self.experiment_name: str | None = None
        self.experiment_id: str | None = None
        self.run_names: list[str] = []
        self.params: list[dict[str, Any]] = []
        self.metrics: list[dict[str, float]] = []
        self.tags: list[dict[str, str]] = []
        self.artifacts: list[tuple[str, dict[str, Any]]] = []
        self.fail_log_dict = False

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri
        self.tracking_uri_calls.append(uri)

    def get_tracking_uri(self) -> str:
        return self.tracking_uri or "file:///previous-store"

    def get_experiment_by_name(self, name: str) -> types.SimpleNamespace | None:
        if name == self.experiment_name:
            return types.SimpleNamespace(experiment_id=self.experiment_id)
        return None

    def create_experiment(self, name: str) -> str:
        self.experiment_name = name
        self.experiment_id = "fake-experiment"
        return self.experiment_id

    def start_run(self, *, run_name: str, experiment_id: str) -> FakeRun:
        assert experiment_id == self.experiment_id
        return FakeRun(self, run_name)

    def log_params(self, params: dict[str, Any]) -> None:
        self.params.append(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.metrics.append(metrics)

    def set_tags(self, tags: dict[str, str]) -> None:
        self.tags.append(tags)

    def log_dict(self, value: dict[str, Any], artifact_file: str) -> None:
        if self.fail_log_dict:
            raise RuntimeError("artifact store failed")
        self.artifacts.append((artifact_file, value))


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, FakeMLflow]:
    fake = FakeMLflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    sys.modules.pop("dsal.mlflow_export", None)
    module = importlib.import_module("dsal.mlflow_export")
    yield module, fake
    sys.modules.pop("dsal.mlflow_export", None)


def write_run(runs_dir: Path, name: str, *, run_type: str = "abtest") -> Path:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    config = {
        "model": "local-test-model",
        "seed": 7,
        "source_fingerprint": f"fingerprint-{run_type}",
        "api_key": "private-credential",
        "options": {"nested": "not-a-scalar-parameter"},
    }
    agent_metric = {
        "abtest": {"false_ship_rate": 0.0},
        "rca": {"exact_match": 0.75},
        "causal": {"strategy_valid_rate": 0.9},
    }[run_type]
    summary = {
        "accuracy": 0.875,
        "n_cases": 40,
        "ignored": None,
        "response_text": "private response content",
        **agent_metric,
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "events.jsonl").write_text('{"private_prompt":"secret-event"}\n', encoding="utf-8")
    (run_dir / "results.jsonl").write_text('{"private_answer":"secret-result"}\n', encoding="utf-8")
    return run_dir


def test_local_success_logs_scalar_params_metrics_fingerprint_and_safe_artifacts(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, fake = exporter
    run_dir = write_run(tmp_path, "local-run")
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["access_token"] = 123456
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    result = module.log_runs_to_mlflow(
        ["local-run"], tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", runs_dir=tmp_path
    )

    assert result == [{"run_name": "local-run", "mlflow_run_id": "mlflow-local-run"}]
    assert fake.tracking_uri == "file:///previous-store"
    assert fake.tracking_uri_calls[0].startswith("sqlite:///")
    assert fake.experiment_name == "ds-decision-agents"
    assert fake.run_names == ["local-run"]
    assert fake.params == [
        {
            "model": "local-test-model",
            "seed": "7",
            "options.nested": "not-a-scalar-parameter",
        }
    ]
    assert fake.metrics == [{"accuracy": 0.875, "n_cases": 40.0, "false_ship_rate": 0.0}]
    assert "access_token" not in fake.metrics[0]
    assert fake.tags == [
        {
            "dsal.run_name": "local-run",
            "dsal.agent_type": "abtest",
            "dsal.source_fingerprint": "fingerprint-abtest",
        }
    ]
    artifacts = dict(fake.artifacts)
    assert set(artifacts) == {"dsal/config.json", "dsal/summary.json"}
    assert artifacts["dsal/config.json"]["source_fingerprint"] == "fingerprint-abtest"
    assert "api_key" not in artifacts["dsal/config.json"]
    assert artifacts["dsal/summary.json"]["accuracy"] == 0.875
    assert "response_text" not in artifacts["dsal/summary.json"]


@pytest.mark.parametrize("run_type", ["abtest", "rca", "causal"])
def test_imports_all_three_run_types(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path, run_type: str
) -> None:
    module, fake = exporter
    write_run(tmp_path, f"{run_type}-run", run_type=run_type)

    module.log_runs_to_mlflow(
        [f"{run_type}-run"], tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", runs_dir=tmp_path
    )

    assert fake.run_names == [f"{run_type}-run"]
    assert fake.tags[0]["dsal.agent_type"] == run_type
    assert fake.tags[0]["dsal.source_fingerprint"] == f"fingerprint-{run_type}"
    assert {
        "abtest": "false_ship_rate",
        "rca": "exact_match",
        "causal": "strategy_valid_rate",
    }[run_type] in fake.metrics[0]


@pytest.mark.parametrize("uri", ["http://mlflow.example", "https://mlflow.example"])
def test_rejects_nonlocal_tracking_uri_without_approval(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path, uri: str
) -> None:
    module, fake = exporter
    write_run(tmp_path, "remote-run")

    with pytest.raises(ValueError, match="remote|local|allow_remote"):
        module.log_runs_to_mlflow(["remote-run"], tracking_uri=uri, runs_dir=tmp_path)

    assert fake.run_names == []
    assert fake.tracking_uri is None


def test_allows_remote_uri_only_with_explicit_approval(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, fake = exporter
    write_run(tmp_path, "approved-run")

    result = module.log_runs_to_mlflow(
        ["approved-run"],
        tracking_uri="https://mlflow.example",
        allow_remote=True,
        runs_dir=tmp_path,
    )

    assert result
    assert fake.tracking_uri == "file:///previous-store"
    assert fake.tracking_uri_calls[-2] == "https://mlflow.example"
    assert fake.run_names == ["approved-run"]


def test_rejects_legacy_file_store_uri(exporter: tuple[Any, FakeMLflow], tmp_path: Path) -> None:
    module, fake = exporter
    write_run(tmp_path, "file-store-run")

    with pytest.raises(ValueError, match="filesystem tracking stores are disabled"):
        module.log_runs_to_mlflow(
            ["file-store-run"], tracking_uri=(tmp_path / "mlruns").as_uri(), runs_dir=tmp_path
        )

    assert fake.run_names == []


def test_plain_local_path_is_converted_to_sqlite_uri(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, fake = exporter
    write_run(tmp_path, "path-run")

    module.log_runs_to_mlflow(
        ["path-run"], tracking_uri=str(tmp_path / "tracking.db"), runs_dir=tmp_path
    )

    assert fake.tracking_uri == "file:///previous-store"
    assert fake.tracking_uri_calls[-2] == f"sqlite:///{tmp_path.resolve() / 'tracking.db'}"


def test_default_sqlite_database_parent_is_created(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, fake = exporter
    write_run(tmp_path, "default-path-run")
    module.DEFAULT_TRACKING_DB = tmp_path / "new" / "nested" / "mlflow.db"

    module.log_runs_to_mlflow(["default-path-run"], runs_dir=tmp_path)

    assert module.DEFAULT_TRACKING_DB.parent.is_dir()
    assert fake.tracking_uri == "file:///previous-store"
    assert fake.tracking_uri_calls[-2] == f"sqlite:///{module.DEFAULT_TRACKING_DB}"


@pytest.mark.skipif(os.name != "posix", reason="POSIX file mode check")
def test_existing_sqlite_database_is_restricted_to_owner(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, _ = exporter
    database = tmp_path / "existing.db"
    database.write_bytes(b"existing local tracking data")
    database.chmod(0o644)

    module._ensure_private_sqlite_parent(database)

    assert database.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX symbolic-link check")
def test_sqlite_database_symbolic_link_is_rejected(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, _ = exporter
    target = tmp_path / "outside.db"
    target.write_bytes(b"existing local tracking data")
    target.chmod(0o644)
    link = tmp_path / "tracking.db"
    link.symlink_to(target)

    with pytest.raises(ValueError, match="must not be a symbolic link"):
        module._ensure_private_sqlite_parent(link)

    assert target.stat().st_mode & 0o777 == 0o644


def test_tracking_uri_is_restored_when_logging_fails(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, fake = exporter
    write_run(tmp_path, "failure-run")
    fake.fail_log_dict = True

    with pytest.raises(RuntimeError, match="artifact store failed"):
        module.log_runs_to_mlflow(
            ["failure-run"],
            tracking_uri="https://mlflow.example",
            allow_remote=True,
            runs_dir=tmp_path,
        )

    assert fake.tracking_uri == "file:///previous-store"
    assert fake.experiment_name == "ds-decision-agents"


def test_driver_qualified_sqlite_uri_is_local_and_creates_parent(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, fake = exporter
    write_run(tmp_path, "driver-run")
    database = tmp_path / "new" / "driver" / "tracking.db"
    tracking_uri = f"sqlite+pysqlite:////{database.as_posix().lstrip('/')}"

    module.log_runs_to_mlflow(["driver-run"], tracking_uri=tracking_uri, runs_dir=tmp_path)

    assert database.parent.is_dir()
    assert fake.tracking_uri == "file:///previous-store"
    assert fake.tracking_uri_calls[-2] == tracking_uri


def test_real_mlflow_uses_default_sqlite_and_logs_only_sanitized_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    module = importlib.import_module("dsal.mlflow_export")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    write_run(runs_dir, "integration-run")
    database = tmp_path / "new" / "nested" / "tracking.db"
    monkeypatch.setattr(module, "DEFAULT_TRACKING_DB", database)
    tracking_uri = f"sqlite:///{database.resolve()}"

    previous_tracking_uri = mlflow.get_tracking_uri()
    try:
        result = module.log_runs_to_mlflow(["integration-run"], runs_dir=runs_dir)
        assert mlflow.get_tracking_uri() == previous_tracking_uri

        client = MlflowClient(tracking_uri=tracking_uri)
        logged = client.get_run(result[0]["mlflow_run_id"])
        assert logged.data.params["model"] == "local-test-model"
        assert "api_key" not in logged.data.params
        assert logged.data.metrics["accuracy"] == 0.875
        artifact_names = {item.path for item in client.list_artifacts(logged.info.run_id, "dsal")}
        assert artifact_names == {"dsal/config.json", "dsal/summary.json"}
        artifact_root = tmp_path / "downloaded"
        config_path = Path(
            client.download_artifacts(logged.info.run_id, "dsal/config.json", str(artifact_root))
        )
        summary_path = Path(
            client.download_artifacts(logged.info.run_id, "dsal/summary.json", str(artifact_root))
        )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert "api_key" not in config
        assert "response_text" not in summary
        if os.name == "posix":
            assert database.parent.stat().st_mode & 0o777 == 0o700
            assert database.stat().st_mode & 0o777 == 0o600
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)


@pytest.mark.parametrize(
    ("config_text", "summary_text", "message"),
    [
        (None, '{"accuracy": 0.5}', "missing"),
        ('{"model": ', '{"accuracy": 0.5}', "config"),
        ('{"model": "ok"}', "{bad json", "summary"),
    ],
)
def test_missing_or_malformed_run_files_are_reported_without_logging(
    exporter: tuple[Any, FakeMLflow],
    tmp_path: Path,
    config_text: str | None,
    summary_text: str,
    message: str,
) -> None:
    module, fake = exporter
    run_dir = tmp_path / "broken-run"
    run_dir.mkdir()
    if config_text is not None:
        (run_dir / "config.json").write_text(config_text, encoding="utf-8")
    (run_dir / "summary.json").write_text(summary_text, encoding="utf-8")

    with pytest.raises((ValueError, FileNotFoundError), match=message):
        module.log_runs_to_mlflow(
            ["broken-run"], tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", runs_dir=tmp_path
        )

    assert fake.run_names == []
    assert fake.artifacts == []


def test_raw_event_and_result_files_are_never_logged(
    exporter: tuple[Any, FakeMLflow], tmp_path: Path
) -> None:
    module, fake = exporter
    run_dir = write_run(tmp_path, "private-run")

    module.log_runs_to_mlflow(
        ["private-run"], tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", runs_dir=tmp_path
    )

    logged_names = {Path(artifact_file).name for artifact_file, _ in fake.artifacts}
    assert logged_names.isdisjoint({"events.jsonl", "results.jsonl"})
    assert {artifact_file for artifact_file, _ in fake.artifacts} == {
        "dsal/config.json",
        "dsal/summary.json",
    }
    assert (run_dir / "events.jsonl").exists()
    assert (run_dir / "results.jsonl").exists()
