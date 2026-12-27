"""Power-aware planning for a portfolio of preregistered experiments.

The planner allocates experiment start weeks under engineering, concurrency, and audience limits.
Priority points are user-supplied planning weights. They are not estimates of treatment effects.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from dsal.abtest.stats_tools import required_sample_size

MAX_EXPERIMENTS = 500
MAX_HORIZON_WEEKS = 52
MAX_PRIORITY_POINTS = 1_000_000


@dataclass(frozen=True)
class ExperimentProposal:
    """A predeclared two-arm experiment and its planning inputs."""

    experiment_id: str
    audience: str
    priority_points: int
    baseline_mean: float
    standard_deviation: float
    mde_relative: float
    engineering_days: int
    alpha: float = 0.05
    target_power: float = 0.8
    preregistered: bool = True
    conflict_groups: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string")
        if not isinstance(self.audience, str) or not self.audience.strip():
            raise ValueError("audience must be a non-empty string")
        _positive_int(self.priority_points, "priority_points", maximum=MAX_PRIORITY_POINTS)
        _nonnegative_int(self.engineering_days, "engineering_days")
        if not isinstance(self.preregistered, bool):
            raise ValueError("preregistered must be a boolean")
        if not isinstance(self.conflict_groups, (list, tuple)):
            raise ValueError("conflict_groups must be a list or tuple of non-empty strings")
        if any(not isinstance(group, str) or not group.strip() for group in self.conflict_groups):
            raise ValueError("conflict_groups must contain only non-empty strings")
        if len(set(self.conflict_groups)) != len(self.conflict_groups):
            raise ValueError("conflict_groups values must be unique")
        object.__setattr__(self, "conflict_groups", tuple(self.conflict_groups))
        # Share the same design validation and sample-size method as the A/B analysis code.
        required_sample_size(
            self.baseline_mean,
            self.standard_deviation,
            self.mde_relative,
            self.alpha,
            self.target_power,
        )


def _positive_int(value: Any, name: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return int(value)


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def plan_experiment_portfolio(
    proposals: Sequence[ExperimentProposal],
    *,
    audience_capacity_per_week: Mapping[str, int],
    engineering_days_per_week: int,
    max_concurrent_experiments: int,
    horizon_weeks: int,
    time_limit_seconds: float = 10.0,
) -> dict[str, Any]:
    """Choose and schedule a high-priority feasible subset of experiment proposals.

    Sample sizes use the existing two-sided, normal-approximation calculation for a 1:1 two-arm
    design. An experiment reserves its full sample over consecutive weeks at its audience's stated
    eligible-participant capacity. Engineering days are charged in the start week. Experiments
    with the same audience cannot overlap. The solver maximizes the sum of priority points, then
    prefers an earlier total start week when priority totals tie.
    """
    if not isinstance(proposals, Sequence) or isinstance(proposals, (str, bytes)):
        raise ValueError("proposals must be a sequence of ExperimentProposal values")
    if len(proposals) > MAX_EXPERIMENTS:
        raise ValueError(f"proposals must contain at most {MAX_EXPERIMENTS} experiments")
    if any(not isinstance(item, ExperimentProposal) for item in proposals):
        raise ValueError("every proposal must be an ExperimentProposal")
    if len({item.experiment_id for item in proposals}) != len(proposals):
        raise ValueError("experiment_id values must be unique")

    if not isinstance(audience_capacity_per_week, Mapping):
        raise ValueError("audience_capacity_per_week must be a mapping")
    capacities: dict[str, int] = {}
    for audience, capacity in audience_capacity_per_week.items():
        if not isinstance(audience, str) or not audience.strip():
            raise ValueError("audience capacity keys must be non-empty strings")
        capacities[audience] = _positive_int(capacity, f"capacity for {audience!r}")
    if not capacities and proposals:
        raise ValueError("audience_capacity_per_week must include each proposed audience")

    engineering_days_per_week = _nonnegative_int(
        engineering_days_per_week, "engineering_days_per_week"
    )
    max_concurrent_experiments = _positive_int(
        max_concurrent_experiments, "max_concurrent_experiments"
    )
    horizon_weeks = _positive_int(horizon_weeks, "horizon_weeks", MAX_HORIZON_WEEKS)
    if (
        isinstance(time_limit_seconds, bool)
        or not isinstance(time_limit_seconds, Real)
        or not math.isfinite(time_limit_seconds)
        or not 0 < time_limit_seconds <= 300
    ):
        raise ValueError("time_limit_seconds must be finite and between 0 and 300")

    variables: list[tuple[ExperimentProposal, int, int, int, int]] = []
    sample_by_id: dict[str, tuple[int, int, int]] = {}
    deferred: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    scheduleable_ids: set[str] = set()
    for item in sorted(proposals, key=lambda proposal: proposal.experiment_id):
        if not item.preregistered:
            excluded.append({"experiment_id": item.experiment_id, "reason": "not_preregistered"})
            continue
        if item.audience not in capacities:
            raise ValueError(
                f"no weekly participant capacity was set for audience {item.audience!r}"
            )
        n_per_arm = int(
            required_sample_size(
                item.baseline_mean,
                item.standard_deviation,
                item.mde_relative,
                item.alpha,
                item.target_power,
            )["n_per_arm"]
        )
        total_participants = 2 * n_per_arm
        capacity = capacities[item.audience]
        runtime_weeks = (total_participants + capacity - 1) // capacity
        sample_by_id[item.experiment_id] = (n_per_arm, total_participants, runtime_weeks)
        if runtime_weeks > horizon_weeks:
            deferred.append(
                {
                    "experiment_id": item.experiment_id,
                    "reason": "runtime_exceeds_horizon",
                    "required_n_per_arm": n_per_arm,
                    "required_participants": total_participants,
                    "runtime_weeks": runtime_weeks,
                }
            )
            continue
        scheduleable_ids.add(item.experiment_id)
        for start_week in range(horizon_weeks - runtime_weeks + 1):
            variables.append((item, start_week, n_per_arm, total_participants, runtime_weeks))

    if not variables:
        return {
            "status": "optimal",
            "objective_priority_points": 0,
            "selected": [],
            "deferred": sorted(deferred, key=lambda row: row["experiment_id"]),
            "excluded": sorted(excluded, key=lambda row: row["experiment_id"]),
            "resource_use": {
                "participant_capacity_reserved": 0,
                "engineering_days": 0,
                "selected_count": 0,
            },
            "solver": {"name": "scipy.optimize.milp (HiGHS)", "message": "No eligible variables."},
        }

    variables_by_id: dict[str, list[int]] = defaultdict(list)
    active_by_week: dict[int, list[int]] = defaultdict(list)
    engineering_by_week: dict[int, list[tuple[int, int]]] = defaultdict(list)
    exclusive_group_by_week: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for index, (item, start_week, _n, _participants, runtime) in enumerate(variables):
        variables_by_id[item.experiment_id].append(index)
        engineering_by_week[start_week].append((index, item.engineering_days))
        for week in range(start_week, start_week + runtime):
            active_by_week[week].append(index)
            for group in _exclusive_groups(item):
                exclusive_group_by_week[(*group, week)].append(index)

    matrix_rows: list[int] = []
    matrix_cols: list[int] = []
    matrix_values: list[float] = []
    upper_bounds: list[float] = []

    def add_constraint(terms: Sequence[tuple[int, int]], upper: int) -> None:
        row = len(upper_bounds)
        for column, coefficient in terms:
            matrix_rows.append(row)
            matrix_cols.append(column)
            matrix_values.append(float(coefficient))
        upper_bounds.append(float(upper))

    for experiment_id in sorted(variables_by_id):
        add_constraint([(index, 1) for index in variables_by_id[experiment_id]], 1)
    for week in range(horizon_weeks):
        if engineering_by_week[week]:
            add_constraint(engineering_by_week[week], engineering_days_per_week)
        if active_by_week[week]:
            add_constraint(
                [(index, 1) for index in active_by_week[week]], max_concurrent_experiments
            )
    for group_week in sorted(exclusive_group_by_week):
        add_constraint([(index, 1) for index in exclusive_group_by_week[group_week]], 1)

    matrix = coo_array(
        (matrix_values, (matrix_rows, matrix_cols)),
        shape=(len(upper_bounds), len(variables)),
    ).tocsc()
    tie_scale = len(variables_by_id) * max(0, horizon_weeks - 1) + 1
    objective = np.asarray(
        [-(item.priority_points * tie_scale) + start for item, start, *_ in variables],
        dtype=float,
    )
    result = milp(
        objective,
        integrality=np.ones(len(variables), dtype=np.uint8),
        bounds=Bounds(np.zeros(len(variables)), np.ones(len(variables))),
        constraints=LinearConstraint(matrix, -np.inf, np.asarray(upper_bounds)),
        options={"time_limit": float(time_limit_seconds), "mip_rel_gap": 0.0},
    )

    status = (
        "optimal" if result.status == 0 else "feasible" if result.x is not None else "no_solution"
    )
    selected: list[dict[str, Any]] = []
    if result.x is not None:
        chosen = [index for index, value in enumerate(result.x) if value >= 0.5]
        _validate_solution(
            chosen, variables, capacities, engineering_days_per_week, max_concurrent_experiments
        )
        for index in chosen:
            item, start_week, n_per_arm, total_participants, runtime = variables[index]
            selected.append(
                {
                    "experiment_id": item.experiment_id,
                    "audience": item.audience,
                    "conflict_groups": list(item.conflict_groups),
                    "priority_points": item.priority_points,
                    "start_week": start_week,
                    "finish_week": start_week + runtime - 1,
                    "runtime_weeks": runtime,
                    "required_n_per_arm": n_per_arm,
                    "required_participants": total_participants,
                    "engineering_days": item.engineering_days,
                }
            )
    selected.sort(key=lambda row: (row["start_week"], row["experiment_id"]))
    selected_ids = {row["experiment_id"] for row in selected}

    if result.x is not None:
        for item in sorted(proposals, key=lambda proposal: proposal.experiment_id):
            if item.experiment_id in scheduleable_ids and item.experiment_id not in selected_ids:
                n_per_arm, total_participants, runtime = sample_by_id[item.experiment_id]
                deferred.append(
                    {
                        "experiment_id": item.experiment_id,
                        "reason": "not_selected_under_constraints",
                        "required_n_per_arm": n_per_arm,
                        "required_participants": total_participants,
                        "runtime_weeks": runtime,
                    }
                )
    else:
        for item in sorted(proposals, key=lambda proposal: proposal.experiment_id):
            if item.experiment_id in scheduleable_ids:
                n_per_arm, total_participants, runtime = sample_by_id[item.experiment_id]
                deferred.append(
                    {
                        "experiment_id": item.experiment_id,
                        "reason": "solver_returned_no_feasible_incumbent",
                        "required_n_per_arm": n_per_arm,
                        "required_participants": total_participants,
                        "runtime_weeks": runtime,
                    }
                )

    mip_gap = getattr(result, "mip_gap", None)
    return {
        "status": status,
        "objective_priority_points": sum(row["priority_points"] for row in selected),
        "selected": selected,
        "deferred": sorted(deferred, key=lambda row: row["experiment_id"]),
        "excluded": sorted(excluded, key=lambda row: row["experiment_id"]),
        "resource_use": {
            "participant_capacity_reserved": sum(row["required_participants"] for row in selected),
            "engineering_days": sum(row["engineering_days"] for row in selected),
            "selected_count": len(selected),
        },
        "solver": {
            "name": "scipy.optimize.milp (HiGHS)",
            "message": str(result.message),
            "optimality_gap": float(mip_gap)
            if mip_gap is not None and math.isfinite(mip_gap)
            else None,
        },
    }


def plan_from_payload(payload: Any, *, time_limit_seconds: float | None = None) -> dict[str, Any]:
    """Validate and solve a JSON-compatible experiment portfolio specification."""
    if not isinstance(payload, MappingABC):
        raise ValueError("portfolio input must be a JSON object")
    required_keys = {
        "experiments",
        "audience_capacity_per_week",
        "engineering_days_per_week",
        "max_concurrent_experiments",
        "horizon_weeks",
    }
    allowed_keys = required_keys | {"time_limit_seconds"}
    missing = sorted(required_keys - set(payload))
    unknown = sorted(set(payload) - allowed_keys)
    if missing:
        raise ValueError(f"missing portfolio fields: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"unknown portfolio fields: {', '.join(unknown)}")
    raw_experiments = payload["experiments"]
    if not isinstance(raw_experiments, list):
        raise ValueError("experiments must be a JSON array")
    experiment_fields = {
        "experiment_id",
        "audience",
        "priority_points",
        "baseline_mean",
        "standard_deviation",
        "mde_relative",
        "engineering_days",
        "alpha",
        "target_power",
        "preregistered",
        "conflict_groups",
    }
    required_experiment_fields = experiment_fields - {
        "alpha",
        "target_power",
        "preregistered",
        "conflict_groups",
    }
    proposals: list[ExperimentProposal] = []
    for index, item in enumerate(raw_experiments):
        if not isinstance(item, MappingABC):
            raise ValueError(f"experiments[{index}] must be a JSON object")
        missing_experiment = sorted(required_experiment_fields - set(item))
        unknown_experiment = sorted(set(item) - experiment_fields)
        if missing_experiment:
            raise ValueError(
                f"experiments[{index}] is missing fields: {', '.join(missing_experiment)}"
            )
        if unknown_experiment:
            raise ValueError(
                f"experiments[{index}] has unknown fields: {', '.join(unknown_experiment)}"
            )
        proposals.append(ExperimentProposal(**item))
    if time_limit_seconds is not None and "time_limit_seconds" in payload:
        raise ValueError("set time_limit_seconds in the input file or on the command, not both")
    return plan_experiment_portfolio(
        proposals,
        audience_capacity_per_week=payload["audience_capacity_per_week"],
        engineering_days_per_week=payload["engineering_days_per_week"],
        max_concurrent_experiments=payload["max_concurrent_experiments"],
        horizon_weeks=payload["horizon_weeks"],
        time_limit_seconds=(
            time_limit_seconds
            if time_limit_seconds is not None
            else payload.get("time_limit_seconds", 10.0)
        ),
    )


def _validate_solution(
    chosen: Sequence[int],
    variables: Sequence[tuple[ExperimentProposal, int, int, int, int]],
    capacities: Mapping[str, int],
    engineering_days_per_week: int,
    max_concurrent_experiments: int,
) -> None:
    active: dict[int, list[ExperimentProposal]] = defaultdict(list)
    engineering: dict[int, int] = defaultdict(int)
    audience_active: dict[tuple[str, str, int], int] = defaultdict(int)
    chosen_ids: set[str] = set()
    for index in chosen:
        item, start, _n, participants, runtime = variables[index]
        if item.experiment_id in chosen_ids:
            raise RuntimeError("solver returned more than one start week for an experiment")
        chosen_ids.add(item.experiment_id)
        if participants > capacities[item.audience] * runtime:
            raise RuntimeError("solver returned a schedule with insufficient audience capacity")
        engineering[start] += item.engineering_days
        for week in range(start, start + runtime):
            active[week].append(item)
            for group in _exclusive_groups(item):
                audience_active[(*group, week)] += 1
    if any(days > engineering_days_per_week for days in engineering.values()):
        raise RuntimeError("solver returned a schedule over the weekly engineering limit")
    if any(len(items) > max_concurrent_experiments for items in active.values()):
        raise RuntimeError("solver returned a schedule over the concurrency limit")
    if any(count > 1 for count in audience_active.values()):
        raise RuntimeError("solver returned overlapping experiments in an exclusive group")


def _exclusive_groups(item: ExperimentProposal) -> tuple[tuple[str, str], ...]:
    """Return the default audience exclusion and any caller-defined overlap groups."""
    return (("audience", item.audience),) + tuple(
        ("conflict", group) for group in item.conflict_groups
    )
