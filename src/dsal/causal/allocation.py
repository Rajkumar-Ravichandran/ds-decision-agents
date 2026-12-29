"""Budget-constrained allocation from externally estimated treatment benefits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_array, vstack


@dataclass(frozen=True)
class TreatmentAllocationResult:
    """An optimal binary allocation and its additive value totals."""

    decisions: pd.Series
    budget: float
    max_treated: int
    group_column: str | None
    max_treated_per_group: int | None
    expected_benefit: float
    treatment_cost: float
    expected_net_benefit: float
    unused_budget: float
    optimality_gap: float
    solver: str

    @property
    def selected_count(self) -> int:
        return int(self.decisions.sum())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible summary. Decisions follow input row order."""
        return {
            "decisions": self.decisions.astype(int).tolist(),
            "budget": self.budget,
            "max_treated": self.max_treated,
            "group_column": self.group_column,
            "max_treated_per_group": self.max_treated_per_group,
            "selected_count": self.selected_count,
            "expected_benefit": self.expected_benefit,
            "treatment_cost": self.treatment_cost,
            "expected_net_benefit": self.expected_net_benefit,
            "unused_budget": self.unused_budget,
            "optimality_gap": self.optimality_gap,
            "solver": self.solver,
        }


def _numeric_column(frame: pd.DataFrame, name: str, *, nonnegative: bool = False) -> np.ndarray:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("column names must be non-empty strings")
    if list(frame.columns).count(name) != 1:
        raise ValueError(f"column {name!r} must exist exactly once")
    values = frame[name]
    if pd.api.types.is_bool_dtype(values.dtype):
        raise ValueError(f"column {name!r} must contain finite numeric values")
    if values.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError(f"column {name!r} must contain finite numeric values")
    try:
        array = pd.to_numeric(values, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError):
        raise ValueError(f"column {name!r} must contain finite numeric values") from None
    if not np.isfinite(array).all():
        raise ValueError(f"column {name!r} must contain finite numeric values")
    if nonnegative and (array < 0).any():
        raise ValueError(f"column {name!r} must contain non-negative values")
    return array


def allocate_treatment(
    candidates: pd.DataFrame,
    *,
    expected_benefit: str,
    treatment_cost: str,
    budget: float,
    max_treated: int | None = None,
    group_column: str | None = None,
    max_treated_per_group: int | None = None,
) -> TreatmentAllocationResult:
    """Maximize additive estimated net benefit under cost and treatment-count limits.

    Each row is one candidate for one treatment decision. ``expected_benefit`` and
    ``treatment_cost`` must use the same units. The optimizer chooses a subset that maximizes
    their difference while keeping total cost within ``budget`` and count within ``max_treated``.
    When both ``group_column`` and ``max_treated_per_group`` are supplied, it also limits the
    selected rows in each group. It selects no candidates with non-positive estimated net benefit.

    This function does not estimate causal effects or validate their identification. Callers must
    supply benefits from a defensible model and evaluate a frozen policy on independent data, for
    example with :func:`dsal.causal.estimators.cross_fitted_policy_value`. The objective is
    additive. It does not model interference, fairness constraints, or shared treatment effects.
    """
    if not isinstance(candidates, pd.DataFrame):
        raise ValueError("candidates must be a pandas DataFrame")
    if isinstance(budget, bool) or not isinstance(budget, Real) or not math.isfinite(budget):
        raise ValueError("budget must be a finite non-negative number")
    budget = float(budget)
    if budget < 0:
        raise ValueError("budget must be a finite non-negative number")
    if max_treated is None:
        max_treated = len(candidates)
    elif isinstance(max_treated, bool) or not isinstance(max_treated, Integral) or max_treated < 0:
        raise ValueError("max_treated must be a non-negative integer or None")
    max_treated = min(int(max_treated), len(candidates))

    if (group_column is None) != (max_treated_per_group is None):
        raise ValueError("group_column and max_treated_per_group must be supplied together")
    group_codes: np.ndarray | None = None
    if group_column is not None:
        if not isinstance(group_column, str) or not group_column.strip():
            raise ValueError("group_column must be a non-empty column name")
        if list(candidates.columns).count(group_column) != 1:
            raise ValueError(f"column {group_column!r} must exist exactly once")
        if (
            isinstance(max_treated_per_group, bool)
            or not isinstance(max_treated_per_group, Integral)
            or max_treated_per_group < 0
        ):
            raise ValueError("max_treated_per_group must be a non-negative integer")
        if candidates[group_column].isna().any():
            raise ValueError(f"group column {group_column!r} must not contain missing values")
        try:
            group_codes, _ = pd.factorize(candidates[group_column], sort=False)
        except (TypeError, ValueError):
            raise ValueError("group values must be scalar and hashable") from None
        max_treated_per_group = min(int(max_treated_per_group), len(candidates))

    benefits = _numeric_column(candidates, expected_benefit)
    costs = _numeric_column(candidates, treatment_cost, nonnegative=True)
    with np.errstate(over="ignore", invalid="ignore"):
        net_benefits = benefits - costs
    if not np.isfinite(net_benefits).all():
        raise ValueError("benefit and cost values must produce finite net benefits")
    eligible = np.flatnonzero(net_benefits > 0)
    decisions = np.zeros(len(candidates), dtype=np.int8)
    optimality_gap = 0.0
    solver_name = "not run"

    if eligible.size and max_treated > 0:
        active_net = net_benefits[eligible]
        active_cost = costs[eligible]
        upper_bounds = np.ones(len(eligible), dtype=float)
        rows = [csr_array(active_cost.reshape(1, -1))]
        limits = [budget]
        if max_treated < len(candidates):
            rows.append(csr_array(np.ones((1, len(eligible)), dtype=float)))
            limits.append(float(max_treated))
        if group_codes is not None:
            for code in np.unique(group_codes[eligible]):
                group_row = (group_codes[eligible] == code).astype(float)
                rows.append(csr_array(group_row.reshape(1, -1)))
                limits.append(float(max_treated_per_group))
        constraints = LinearConstraint(vstack(rows, format="csr"), -np.inf, limits)
        result = milp(
            c=-active_net,
            integrality=np.ones(len(eligible), dtype=np.uint8),
            bounds=Bounds(np.zeros(len(eligible)), upper_bounds),
            constraints=constraints,
            options={"presolve": True},
        )
        if result.status != 0 or result.x is None or not np.isfinite(result.x).all():
            raise RuntimeError(
                f"treatment allocation solver did not reach an optimum: {result.message}"
            )
        active_decisions = np.rint(result.x).astype(np.int8)
        selected_count = int(active_decisions.sum())
        selected_positions = eligible[active_decisions == 1]
        exact_cost = sum(
            (Decimal(str(costs[index])) for index in selected_positions),
            Decimal(0),
        )
        if exact_cost > Decimal(str(budget)) or selected_count > max_treated:
            raise RuntimeError("treatment allocation solver returned an infeasible solution")
        if group_codes is not None and max_treated_per_group is not None:
            selected_group_codes = group_codes[selected_positions]
            if any(
                np.count_nonzero(selected_group_codes == code) > max_treated_per_group
                for code in np.unique(selected_group_codes)
            ):
                raise RuntimeError(
                    "treatment allocation solver returned a group-infeasible solution"
                )
        decisions[eligible] = active_decisions
        gap = getattr(result, "mip_gap", None)
        if gap is not None and math.isfinite(float(gap)):
            optimality_gap = float(gap)
        solver_name = "scipy.optimize.milp (HiGHS)"

    selected_positions = np.flatnonzero(decisions)
    exact_benefit = sum((Decimal(str(benefits[index])) for index in selected_positions), Decimal(0))
    exact_total_cost = sum((Decimal(str(costs[index])) for index in selected_positions), Decimal(0))
    total_benefit = float(exact_benefit)
    total_cost = float(exact_total_cost)
    if not math.isfinite(total_benefit) or not math.isfinite(total_cost):
        raise RuntimeError("treatment allocation totals exceed the finite numeric range")
    policy = pd.Series(decisions, index=candidates.index, name="recommended_treatment")
    return TreatmentAllocationResult(
        decisions=policy,
        budget=budget,
        max_treated=max_treated,
        group_column=group_column,
        max_treated_per_group=max_treated_per_group,
        expected_benefit=total_benefit,
        treatment_cost=total_cost,
        expected_net_benefit=float(exact_benefit - exact_total_cost),
        unused_budget=float(max(Decimal(0), Decimal(str(budget)) - exact_total_cost)),
        optimality_gap=optimality_gap,
        solver=solver_name,
    )
