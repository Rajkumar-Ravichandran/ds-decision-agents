"""Small, deterministic metrics for binary probability calibration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import Any

_EPSILON = 1e-15


def binary_brier_loss(probability: float, outcome: int) -> float:
    """Return squared error for one binary probability prediction."""
    return (probability - outcome) ** 2


def binary_log_loss(probability: float, outcome: int) -> float:
    """Return binary log loss with finite values at probability endpoints."""
    return -outcome * math.log(max(probability, _EPSILON)) - (1 - outcome) * math.log(
        max(1 - probability, _EPSILON)
    )


def equal_width_ece(
    probabilities: Sequence[float],
    outcomes: Sequence[int],
    bins: int = 10,
    *,
    include_empty: bool = False,
) -> tuple[float | None, list[dict[str, Any]]]:
    """Return equal-width expected calibration error and populated reliability bins."""
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must have equal lengths")
    if not probabilities:
        empty = [
            {
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "count": 0,
                "confidence": None,
                "accuracy": None,
            }
            for index in range(bins)
        ]
        return None, empty if include_empty else []

    checked: list[tuple[float, int]] = []
    for probability, outcome in zip(probabilities, outcomes, strict=True):
        if isinstance(probability, bool) or not isinstance(probability, Real):
            raise ValueError("probabilities must be finite numbers between 0 and 1")
        value = float(probability)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("probabilities must be finite numbers between 0 and 1")
        if type(outcome) is not int or outcome not in (0, 1):
            raise ValueError("outcomes must be integer 0 or 1")
        checked.append((value, outcome))

    reliability: list[dict[str, Any]] = []
    weighted_gap = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [
            (probability, outcome)
            for probability, outcome in checked
            if lower <= probability < upper or (index == bins - 1 and probability == 1)
        ]
        if not members:
            if include_empty:
                reliability.append(
                    {
                        "lower": lower,
                        "upper": upper,
                        "count": 0,
                        "confidence": None,
                        "accuracy": None,
                    }
                )
            continue
        confidence = sum(probability for probability, _ in members) / len(members)
        accuracy = sum(outcome for _, outcome in members) / len(members)
        weighted_gap += len(members) / len(checked) * abs(confidence - accuracy)
        reliability.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(members),
                "confidence": confidence,
                "accuracy": accuracy,
            }
        )
    return weighted_gap, reliability
