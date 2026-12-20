"""Offline calibration and update scoring for agent memory confidence outputs."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

_EFFECTS = {"support", "contradict", "neutral"}
_MAX_INPUT_BYTES = 64 * 1024 * 1024
_MAX_ROWS = 1_000_000
_EPSILON = 1e-15


def load_memory_predictions(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate one paired before/after belief update per JSONL row."""
    return _parse_memory_predictions(_read_memory_prediction_bytes(path))


def _read_memory_prediction_bytes(path: str | Path) -> bytes:
    source = Path(path).expanduser()
    if source.is_symlink() or not source.is_file():
        raise ValueError("memory prediction input must be a regular file, not a symlink")
    with source.open("rb") as stream:
        content = stream.read(_MAX_INPUT_BYTES + 1)
    if len(content) > _MAX_INPUT_BYTES:
        raise ValueError("memory prediction input is above the 64 MiB limit")
    return content


def _parse_memory_predictions(content: bytes) -> list[dict[str, Any]]:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("memory prediction input must be UTF-8") from error
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for line_number, line in enumerate(text.splitlines(), 1):
        if len(rows) >= _MAX_ROWS:
            raise ValueError("memory prediction input has more than 1,000,000 rows")
        if not line.strip():
            raise ValueError(f"memory prediction line {line_number} must not be blank")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"memory prediction line {line_number} is invalid JSON") from error
        rows.append(_validate_row(row, line_number, seen))
    if not rows:
        raise ValueError("memory prediction input must contain at least one row")
    return rows


def _validate_row(row: Any, line_number: int, seen: set[tuple[str, str, str]]) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"memory prediction line {line_number} must be an object")
    required = {
        "system",
        "case_id",
        "belief_id",
        "network_type",
        "outcome",
        "confidence_before",
        "confidence_after",
        "evidence_effect",
    }
    if not required <= row.keys():
        missing = ", ".join(sorted(required - row.keys()))
        raise ValueError(f"memory prediction line {line_number} is missing: {missing}")
    for key in ("system", "case_id", "belief_id"):
        value = row[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"memory prediction line {line_number} {key} must be a non-empty string"
            )
    network = row["network_type"]
    if not isinstance(network, str) or not network.strip():
        raise ValueError(
            f"memory prediction line {line_number} network_type must be a non-empty string"
        )
    outcome = row["outcome"]
    if type(outcome) is not int or outcome not in (0, 1):
        raise ValueError(f"memory prediction line {line_number} outcome must be integer 0 or 1")
    for key in ("confidence_before", "confidence_after"):
        value = row[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"memory prediction line {line_number} {key} must be finite numeric")
        if not 0 <= value <= 1:
            raise ValueError(f"memory prediction line {line_number} {key} must be between 0 and 1")
    effect = row["evidence_effect"]
    if not isinstance(effect, str) or effect not in _EFFECTS:
        raise ValueError(
            f"memory prediction line {line_number} evidence_effect must be one of {sorted(_EFFECTS)}"
        )
    identity = (row["system"], row["case_id"], row["belief_id"])
    if identity in seen:
        raise ValueError(f"memory prediction line {line_number} duplicates system/case/belief")
    seen.add(identity)
    return row


def _brier(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([(row[key] - row["outcome"]) ** 2 for row in rows]))


def _log_loss(rows: list[dict[str, Any]], key: str) -> float:
    return float(
        np.mean(
            [
                -row["outcome"] * math.log(max(row[key], _EPSILON))
                - (1 - row["outcome"]) * math.log(max(1 - row[key], _EPSILON))
                for row in rows
            ]
        )
    )


def _ece(rows: list[dict[str, Any]], key: str, bins: int) -> tuple[float, list[dict[str, Any]]]:
    reliability: list[dict[str, Any]] = []
    weighted_gap = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [
            row
            for row in rows
            if lower <= row[key] < upper or (index == bins - 1 and row[key] == 1)
        ]
        if not members:
            continue
        confidence = float(np.mean([row[key] for row in members]))
        accuracy = float(np.mean([row["outcome"] for row in members]))
        weighted_gap += len(members) / len(rows) * abs(confidence - accuracy)
        reliability.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(members),
                "confidence": confidence,
                "accuracy": accuracy,
            }
        )
    return float(weighted_gap), reliability


def _metrics(rows: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    brier_before = _brier(rows, "confidence_before")
    brier_after = _brier(rows, "confidence_after")
    before_ece, before_bins = _ece(rows, "confidence_before", bins)
    after_ece, after_bins = _ece(rows, "confidence_after", bins)
    directional = [row for row in rows if row["evidence_effect"] != "neutral"]
    neutral = [row for row in rows if row["evidence_effect"] == "neutral"]
    correct_updates = sum(
        row["confidence_after"] > row["confidence_before"]
        if row["evidence_effect"] == "support"
        else row["confidence_after"] < row["confidence_before"]
        for row in directional
    )
    return {
        "n_beliefs": len(rows),
        "n_cases": len({row["case_id"] for row in rows}),
        "brier_before": brier_before,
        "brier_after": brier_after,
        "brier_improvement": brier_before - brier_after,
        "log_loss_before": _log_loss(rows, "confidence_before"),
        "log_loss_after": _log_loss(rows, "confidence_after"),
        "ece_before": before_ece,
        "ece_after": after_ece,
        "reliability_bins_before": before_bins,
        "reliability_bins_after": after_bins,
        "n_directional_updates": len(directional),
        "directional_update_rate": correct_updates / len(directional) if directional else None,
        "n_neutral_updates": len(neutral),
        "neutral_change_rate": (
            sum(abs(row["confidence_after"] - row["confidence_before"]) > 1e-12 for row in neutral)
            / len(neutral)
            if neutral
            else None
        ),
    }


def _bootstrap_intervals(
    rows: list[dict[str, Any]], replicates: int, seed: int
) -> dict[str, list[float] | None]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["case_id"]].append(row)
    if len(groups) < 2:
        return {"brier_improvement_95": None, "directional_update_rate_95": None}

    case_ids = sorted(groups)
    group_counts = np.asarray([len(groups[case_id]) for case_id in case_ids], dtype=np.int64)
    group_brier = np.asarray(
        [
            sum(
                (row["confidence_before"] - row["outcome"]) ** 2
                - (row["confidence_after"] - row["outcome"]) ** 2
                for row in groups[case_id]
            )
            for case_id in case_ids
        ],
        dtype=float,
    )
    group_direction_total = np.asarray(
        [
            sum(row["evidence_effect"] != "neutral" for row in groups[case_id])
            for case_id in case_ids
        ],
        dtype=np.int64,
    )
    group_direction_correct = np.asarray(
        [
            sum(
                row["confidence_after"] > row["confidence_before"]
                if row["evidence_effect"] == "support"
                else row["confidence_after"] < row["confidence_before"]
                if row["evidence_effect"] == "contradict"
                else False
                for row in groups[case_id]
            )
            for case_id in case_ids
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    brier_values: list[float] = []
    update_values: list[float] = []
    for _ in range(replicates):
        sampled_indices = rng.integers(0, len(case_ids), size=len(case_ids))
        total_rows = int(group_counts[sampled_indices].sum())
        brier_values.append(float(group_brier[sampled_indices].sum() / total_rows))
        total_directional = int(group_direction_total[sampled_indices].sum())
        if total_directional:
            update_values.append(
                float(group_direction_correct[sampled_indices].sum() / total_directional)
            )
    return {
        "brier_improvement_95": [
            float(value) for value in np.quantile(brier_values, [0.025, 0.975])
        ],
        "directional_update_rate_95": (
            [float(value) for value in np.quantile(update_values, [0.025, 0.975])]
            if update_values
            else None
        ),
    }


def _paired_system_comparison(
    system_a: str,
    system_b: str,
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    by_key_a = {(row["case_id"], row["belief_id"]): row for row in rows_a}
    by_key_b = {(row["case_id"], row["belief_id"]): row for row in rows_b}
    matched_keys = sorted(by_key_a.keys() & by_key_b.keys())
    pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for case_id, belief_id in matched_keys:
        row_a, row_b = by_key_a[(case_id, belief_id)], by_key_b[(case_id, belief_id)]
        if (
            row_a["outcome"] != row_b["outcome"]
            or row_a["evidence_effect"] != row_b["evidence_effect"]
        ):
            raise ValueError(
                f"paired systems disagree on labels for case {case_id!r}, belief {belief_id!r}"
            )
        pairs.append((case_id, row_a, row_b))

    if not pairs:
        return {
            "system_a": system_a,
            "system_b": system_b,
            "n_matched_beliefs": 0,
            "n_matched_cases": 0,
            "system_a_minus_b": None,
            "bootstrap_95_ci": None,
        }

    def differences(matched: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        brier_after = [
            (row_a["confidence_after"] - row_a["outcome"]) ** 2
            - (row_b["confidence_after"] - row_b["outcome"]) ** 2
            for _, row_a, row_b in matched
        ]
        improvement = [
            (row_a["confidence_before"] - row_a["outcome"]) ** 2
            - (row_a["confidence_after"] - row_a["outcome"]) ** 2
            - (row_b["confidence_before"] - row_b["outcome"]) ** 2
            + (row_b["confidence_after"] - row_b["outcome"]) ** 2
            for _, row_a, row_b in matched
        ]
        log_loss_after = [
            -row_a["outcome"] * math.log(max(row_a["confidence_after"], _EPSILON))
            - (1 - row_a["outcome"]) * math.log(max(1 - row_a["confidence_after"], _EPSILON))
            + row_b["outcome"] * math.log(max(row_b["confidence_after"], _EPSILON))
            + (1 - row_b["outcome"]) * math.log(max(1 - row_b["confidence_after"], _EPSILON))
            for _, row_a, row_b in matched
        ]
        directional = [
            (row_a, row_b) for _, row_a, row_b in matched if row_a["evidence_effect"] != "neutral"
        ]

        def update_correct(row: dict[str, Any]) -> bool:
            return (
                row["confidence_after"] > row["confidence_before"]
                if row["evidence_effect"] == "support"
                else row["confidence_after"] < row["confidence_before"]
            )

        rate_delta = (
            sum(update_correct(row_a) for row_a, _ in directional) / len(directional)
            - sum(update_correct(row_b) for _, row_b in directional) / len(directional)
            if directional
            else None
        )
        return {
            "brier_after_delta": float(np.mean(brier_after)),
            "brier_improvement_delta": float(np.mean(improvement)),
            "log_loss_after_delta": float(np.mean(log_loss_after)),
            "directional_update_rate_delta": rate_delta,
        }

    estimate = differences(pairs)
    by_case: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for pair in pairs:
        by_case[pair[0]].append(pair)
    intervals: dict[str, list[float] | None] = {
        "brier_after_delta_95": None,
        "brier_improvement_delta_95": None,
        "log_loss_after_delta_95": None,
        "directional_update_rate_delta_95": None,
    }
    if len(by_case) >= 2:
        case_ids = sorted(by_case)
        rng = np.random.default_rng(seed)
        draws: dict[str, list[float]] = {name: [] for name in intervals}
        for _ in range(replicates):
            sampled = rng.integers(0, len(case_ids), size=len(case_ids))
            boot_pairs = [pair for index in sampled for pair in by_case[case_ids[int(index)]]]
            values = differences(boot_pairs)
            for metric, interval_name in (
                ("brier_after_delta", "brier_after_delta_95"),
                ("brier_improvement_delta", "brier_improvement_delta_95"),
                ("log_loss_after_delta", "log_loss_after_delta_95"),
                ("directional_update_rate_delta", "directional_update_rate_delta_95"),
            ):
                if values[metric] is not None:
                    draws[interval_name].append(values[metric])
        intervals = {
            name: [float(value) for value in np.quantile(values, [0.025, 0.975])]
            if values
            else None
            for name, values in draws.items()
        }

    return {
        "system_a": system_a,
        "system_b": system_b,
        "n_matched_beliefs": len(pairs),
        "n_matched_cases": len(by_case),
        "system_a_minus_b": estimate,
        "bootstrap_95_ci": intervals if len(by_case) >= 2 else None,
    }


def evaluate_memory_predictions(
    rows: list[dict[str, Any]], *, bins: int = 10, bootstrap_replicates: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """Score calibration and directional belief updates by system and memory network."""
    if type(bins) is not int or not 2 <= bins <= 100:
        raise ValueError("bins must be an integer from 2 to 100")
    if isinstance(bootstrap_replicates, bool) or not isinstance(bootstrap_replicates, int):
        raise ValueError("bootstrap_replicates must be an integer from 100 to 10,000")
    if not 100 <= bootstrap_replicates <= 10_000:
        raise ValueError("bootstrap_replicates must be an integer from 100 to 10,000")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(rows, list):
        raise ValueError("memory prediction input must be a list of objects")
    seen: set[tuple[str, str, str]] = set()
    validated = [_validate_row(row, index, seen) for index, row in enumerate(rows, 1)]
    if not validated:
        raise ValueError("memory prediction input must contain at least one row")

    systems: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in validated:
        systems[row["system"]].append(row)
    results: dict[str, Any] = {}
    for system, system_rows in sorted(systems.items()):
        metrics = _metrics(system_rows, bins)
        metrics["bootstrap_95_ci"] = _bootstrap_intervals(system_rows, bootstrap_replicates, seed)
        metrics["by_network_type"] = {
            network: _metrics([row for row in system_rows if row["network_type"] == network], bins)
            for network in sorted({row["network_type"] for row in system_rows})
        }
        results[system] = metrics

    paired_comparisons = [
        _paired_system_comparison(
            system_a,
            system_b,
            systems[system_a],
            systems[system_b],
            replicates=bootstrap_replicates,
            seed=seed + index,
        )
        for index, (system_a, system_b) in enumerate(combinations(sorted(systems), 2))
    ]

    return {
        "schema_version": 1,
        "method": "binary belief calibration with paired before/after confidence and case-cluster bootstrap",
        "bins": bins,
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "input": {"sha256": None, "size_bytes": None, "rows": len(validated)},
        "systems": results,
        "paired_system_comparisons": paired_comparisons,
        "interpretation_limits": [
            "Confidence must mean a probability that the time-scoped claim is true.",
            "Evidence effects are assigned by the benchmark author; the evaluator does not infer evidence quality.",
            "Directional update rate checks movement only. Brier and log loss score whether the update improved calibration.",
            "ECE depends on bin count and can be unstable for small samples; report proper scores and intervals with it.",
            "Results describe supplied labels and captured confidence. They do not prove reasoning quality or memory completeness.",
        ],
    }


def evaluate_memory_file(
    path: str | Path, *, bins: int = 10, bootstrap_replicates: int = 1000, seed: int = 0
) -> dict[str, Any]:
    content = _read_memory_prediction_bytes(path)
    rows = _parse_memory_predictions(content)
    result = evaluate_memory_predictions(
        rows,
        bins=bins,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    result["input"] = {
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "rows": len(rows),
    }
    return result
