"""Import completed decision-agent runs into an optional MLflow tracking store."""

from __future__ import annotations

import importlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from dsal.paths import RUNS_DIR
from dsal.run_paths import run_directory, run_file

DEFAULT_EXPERIMENT = "ds-decision-agents"
DEFAULT_TRACKING_DB = Path.home() / ".cache" / "ds-agent-lab" / "mlflow.db"
SENSITIVE_KEY_PARTS = {
    "apikey",
    "authorization",
    "credential",
    "credentials",
    "password",
    "prompt",
    "prompts",
    "question",
    "questions",
    "query",
    "response",
    "responses",
    "secret",
    "secrets",
    "token",
}
MAX_MLFLOW_KEY_LENGTH = 250
MAX_MLFLOW_VALUE_LENGTH = 500


def _read_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"missing {label}: {path.name}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {path.name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path.name}")
    return value


def _key_parts(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def _is_sensitive_key(value: str) -> bool:
    parts = _key_parts(value)
    compact = re.sub(r"[^a-z0-9]", "", value.casefold())
    return bool(parts & SENSITIVE_KEY_PARTS) or any(
        fragment in compact
        for fragment in ("apikey", "authorization", "credential", "password", "secret", "token")
    )


def _safe_artifact_value(value: Any, *, parent_key: str = "") -> Any:
    """Remove content-bearing fields from config metadata before artifact logging."""
    if isinstance(value, dict):
        return {
            str(key): _safe_artifact_value(item, parent_key=str(key))
            for key, item in value.items()
            if not _is_sensitive_key(str(key))
        }
    if isinstance(value, list):
        return [_safe_artifact_value(item, parent_key=parent_key) for item in value]
    if isinstance(value, str) and (
        len(value) > MAX_MLFLOW_VALUE_LENGTH or _is_sensitive_key(parent_key)
    ):
        return "[omitted]"
    return value


def _safe_summary_value(value: Any) -> Any:
    """Keep aggregate scalar values and containers, and omit all free text."""
    if isinstance(value, dict):
        return {
            str(key): _safe_summary_value(item)
            for key, item in value.items()
            if not _is_sensitive_key(str(key))
        }
    if isinstance(value, list):
        return [_safe_summary_value(item) for item in value]
    if isinstance(value, str):
        return "[omitted]"
    return value


def _scalar_values(value: Any, prefix: str = "") -> dict[str, Any]:
    found: dict[str, Any] = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            found.update(_scalar_values(item, name))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            name = f"{prefix}.{index}" if prefix else str(index)
            found.update(_scalar_values(item, name))
    elif prefix:
        found[prefix] = value
    return found


def _mlflow_key(name: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._-")
    if not key:
        raise ValueError("run metadata contains an empty MLflow key")
    if len(key) > MAX_MLFLOW_KEY_LENGTH:
        raise ValueError(f"run metadata key exceeds {MAX_MLFLOW_KEY_LENGTH} characters")
    return key


def _parameters(config: dict[str, Any]) -> dict[str, str]:
    parameters: dict[str, str] = {}
    for name, value in _scalar_values(config).items():
        if _is_sensitive_key(name) or name.casefold().endswith("source_fingerprint"):
            continue
        if isinstance(value, str):
            rendered = value
        elif isinstance(value, bool):
            rendered = str(value).lower()
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            rendered = str(value)
        else:
            continue
        if len(rendered) > MAX_MLFLOW_VALUE_LENGTH:
            continue
        key = _mlflow_key(name)
        if key in parameters:
            raise ValueError(f"run configuration has duplicate MLflow parameter key: {key}")
        parameters[key] = rendered
    return parameters


def _metrics(summary: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for name, value in _scalar_values(summary).items():
        if _is_sensitive_key(name):
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            continue
        numeric = float(value)
        if not math.isfinite(numeric):
            continue
        key = _mlflow_key(name)
        if key in metrics:
            raise ValueError(f"run summary has duplicate MLflow metric key: {key}")
        metrics[key] = numeric
    return metrics


def _agent_type(summary: dict[str, Any]) -> str:
    if "false_ship_rate" in summary:
        return "abtest"
    if "strategy_valid_rate" in summary:
        return "causal"
    if "exact_match" in summary:
        return "rca"
    return "unknown"


def _tracking_uri(uri: str | None, *, allow_remote: bool) -> str:
    if uri is None:
        database = DEFAULT_TRACKING_DB.expanduser().resolve()
        return f"sqlite:///{database}"
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("tracking_uri must be a non-empty string")
    parsed = urlsplit(uri)
    scheme = parsed.scheme.casefold()
    if scheme == "file":
        raise ValueError(
            "MLflow filesystem tracking stores are disabled by default in MLflow 3. "
            "Use a SQLite URI such as sqlite:////absolute/path/mlflow.db."
        )
    is_sqlite = scheme == "sqlite" or scheme.startswith("sqlite+")
    local = not scheme or is_sqlite
    if scheme in {"http", "https"}:
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if not local and not allow_remote:
        raise ValueError("non-local MLflow tracking URI requires allow_remote=True")
    if not scheme:
        database = Path(uri).expanduser().resolve()
        return f"sqlite:///{database}"
    return uri


def _sqlite_database_path(uri: str) -> Path | None:
    """Return a file-backed SQLite path from an MLflow SQLite URI."""
    parsed = urlsplit(uri)
    scheme = parsed.scheme.casefold()
    if not (scheme == "sqlite" or scheme.startswith("sqlite+")) or parsed.netloc:
        return None
    raw_path = unquote(parsed.path)
    if raw_path.startswith("//"):
        raw_path = raw_path[1:]
    elif raw_path.startswith("/"):
        raw_path = raw_path[1:]
    if not raw_path or raw_path == ":memory:" or raw_path.startswith("file:"):
        return None
    return Path(raw_path).expanduser()


def _ensure_private_sqlite_parent(database_path: Path) -> None:
    """Create private SQLite paths and enforce owner-only database modes on POSIX."""
    pending: list[Path] = []
    current = database_path.parent
    while not current.exists():
        pending.append(current)
        if current.parent == current:
            break
        current = current.parent
    for directory in reversed(pending):
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            if not directory.is_dir():
                raise
    try:
        descriptor = os.open(database_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        if database_path.is_symlink():
            raise ValueError("SQLite tracking database must not be a symbolic link") from None
        if not database_path.is_file():
            raise ValueError("SQLite tracking database path must be a regular file") from None
        if os.name == "posix":
            try:
                os.chmod(database_path, 0o600)
            except OSError as exc:
                raise PermissionError(
                    "cannot set owner-only permissions on the SQLite tracking database"
                ) from exc
        return
    else:
        os.close(descriptor)


def _prepare_run(runs_dir: Path, run_name: str) -> dict[str, Any]:
    directory = run_directory(runs_dir, run_name)
    config = _read_object(run_file(directory, "config.json"), label="run config")
    summary = _read_object(run_file(directory, "summary.json"), label="run summary")
    fingerprint = config.get("source_fingerprint")
    return {
        "name": run_name,
        "config": config,
        "safe_config": _safe_artifact_value(config),
        "summary": summary,
        "safe_summary": _safe_summary_value(summary),
        "parameters": _parameters(config),
        "metrics": _metrics(summary),
        "agent_type": _agent_type(summary),
        "source_fingerprint": fingerprint if isinstance(fingerprint, str) else "",
    }


def log_runs_to_mlflow(
    run_names: Sequence[str],
    *,
    experiment_name: str = DEFAULT_EXPERIMENT,
    tracking_uri: str | None = None,
    allow_remote: bool = False,
    runs_dir: str | Path = RUNS_DIR,
) -> list[dict[str, str]]:
    """Log completed run parameters, aggregate metrics, and safe artifacts to MLflow.

    The default tracking store is local. A non-local tracking URI requires explicit consent via
    ``allow_remote=True``. Only sanitized ``config.json`` and aggregate ``summary.json`` are
    logged. Per-scenario results and model/tool event traces are never logged.
    """
    if not isinstance(run_names, Sequence) or isinstance(run_names, (str, bytes)) or not run_names:
        raise ValueError("at least one run name is required")
    if any(not isinstance(name, str) for name in run_names):
        raise ValueError("run names must be strings")
    if len(set(run_names)) != len(run_names):
        raise ValueError("run names must be unique")
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError("experiment_name must be a non-empty string")

    uri = _tracking_uri(tracking_uri, allow_remote=allow_remote)
    prepared = [_prepare_run(Path(runs_dir), name) for name in run_names]
    try:
        mlflow = importlib.import_module("mlflow")
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional MLflow extra with `uv sync --extra mlflow`."
        ) from exc

    database_path = _sqlite_database_path(uri)
    if database_path is not None:
        _ensure_private_sqlite_parent(database_path)
    previous_tracking_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(uri)
        experiment = mlflow.get_experiment_by_name(experiment_name.strip())
        if experiment is None:
            experiment_id = mlflow.create_experiment(experiment_name.strip())
        else:
            experiment_id = experiment.experiment_id
        results: list[dict[str, str]] = []
        for run in prepared:
            tags = {
                "dsal.run_name": run["name"],
                "dsal.agent_type": run["agent_type"],
            }
            if run["source_fingerprint"]:
                tags["dsal.source_fingerprint"] = run["source_fingerprint"]
            with mlflow.start_run(run_name=run["name"], experiment_id=experiment_id) as active_run:
                mlflow.set_tags(tags)
                if run["parameters"]:
                    mlflow.log_params(run["parameters"])
                if run["metrics"]:
                    mlflow.log_metrics(run["metrics"])
                mlflow.log_dict(run["safe_config"], "dsal/config.json")
                mlflow.log_dict(run["safe_summary"], "dsal/summary.json")
                results.append({"run_name": run["name"], "mlflow_run_id": active_run.info.run_id})
        return results
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)
