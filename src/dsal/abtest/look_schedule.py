from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .limits import MAX_BINOMIAL_COUNT


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_binary_look_schedule(path: Path) -> dict[str, Any]:
    """Load and validate a versioned binary A/B look schedule, with its file hash."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read look schedule: {path}") from exc
    try:
        payload = json.loads(raw, object_pairs_hook=_object_without_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("look schedule must be valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("look schedule must be a JSON object")
    if set(payload) != {"schema_version", "alpha", "looks"}:
        raise ValueError("look schedule must contain only schema_version, alpha, and looks")
    if (
        isinstance(payload["schema_version"], bool)
        or not isinstance(payload["schema_version"], int)
        or payload["schema_version"] != 1
    ):
        raise ValueError("look schedule schema_version must be 1")
    alpha = payload["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError("look schedule alpha must be between zero and one")
    looks = payload["looks"]
    if not isinstance(looks, list) or not looks:
        raise ValueError("look schedule must contain at least one look")
    previous_sizes = {"control_n": 0, "treatment_n": 0}
    for number, look in enumerate(looks, start=1):
        if not isinstance(look, dict) or set(look) != {"control_n", "treatment_n"}:
            raise ValueError(f"look {number} must contain only control_n and treatment_n")
        for arm in ("control_n", "treatment_n"):
            size = look[arm]
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(f"look {number} {arm} must be a positive integer")
            if size > MAX_BINOMIAL_COUNT:
                raise ValueError(f"look {number} {arm} must not exceed {MAX_BINOMIAL_COUNT}")
            if size < previous_sizes[arm]:
                raise ValueError(f"look {number} {arm} cannot decrease from the previous look")
            previous_sizes[arm] = size
    return {
        "alpha": float(alpha),
        "looks": looks,
        "planned_looks": len(looks),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
