"""Budget-constrained allocation from externally estimated treatment benefits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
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


@dataclass(frozen=True)
class RiskAdjustedTreatmentAllocationResult:
    """A treatment plan scored by mean value and lower-tail CVaR across joint draws."""

    decisions: pd.Series
    budget: float
    max_treated: int
    group_column: str | None
    max_treated_per_group: int | None
    treatment_cost: float
    unused_budget: float
    expected_net_benefit: float
    lower_tail_cvar: float
    risk_adjusted_value: float
    risk_aversion: float
    tail_probability: float
    scenario_count: int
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
            "treatment_cost": self.treatment_cost,
            "unused_budget": self.unused_budget,
            "expected_net_benefit": self.expected_net_benefit,
            "lower_tail_cvar": self.lower_tail_cvar,
            "risk_adjusted_value": self.risk_adjusted_value,
            "risk_aversion": self.risk_aversion,
            "tail_probability": self.tail_probability,
            "scenario_count": self.scenario_count,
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


def _lower_tail_cvar(values: np.ndarray, tail_probability: float) -> float:
    """Return the empirical mean of the lowest probability mass, with fractional boundary weight."""
    ordered = np.sort(values)
    tail_mass = tail_probability * len(ordered)
    whole = min(int(math.floor(tail_mass + 1e-12)), len(ordered))
    boundary_weight = tail_mass - whole
    result = 0.0
    if whole:
        result = float(ordered[:whole].mean()) * (whole / tail_mass)
    if whole < len(ordered) and boundary_weight > 1e-12:
        result += (boundary_weight / tail_mass) * float(ordered[whole])
    return result


def allocate_treatment_risk_adjusted(
    candidates: pd.DataFrame,
    *,
    benefit_draws: ArrayLike,
    treatment_cost: str,
    budget: float,
    risk_aversion: float = 0.5,
    tail_probability: float = 0.1,
    max_treated: int | None = None,
    group_column: str | None = None,
    max_treated_per_group: int | None = None,
) -> RiskAdjustedTreatmentAllocationResult:
    """Optimize treatment under a budget using joint benefit draws and lower-tail CVaR.

    ``benefit_draws`` must have shape ``(draws, candidates)``. Each row is one joint bootstrap
    or posterior draw across candidates. Keep candidates paired within each draw to preserve
    their dependence. The objective blends mean portfolio net benefit with its empirical lower
    tail CVaR. ``risk_aversion=0`` optimizes the mean; ``risk_aversion=1`` optimizes only the
    lower-tail CVaR. Costs are deterministic and are subtracted in every draw.

    This function does not estimate causal effects, validate the draw-generating method, or
    establish fairness. Estimate benefits without final evaluation outcomes, freeze the selected
    policy, and evaluate it on independent data. The additive portfolio assumption does not model
    interference or interactions between treatment decisions.
    """
    if not isinstance(candidates, pd.DataFrame):
        raise ValueError("candidates must be a pandas DataFrame")
    if isinstance(budget, bool) or not isinstance(budget, Real) or not math.isfinite(budget):
        raise ValueError("budget must be a finite non-negative number")
    budget = float(budget)
    if budget < 0:
        raise ValueError("budget must be a finite non-negative number")
    if (
        isinstance(risk_aversion, bool)
        or not isinstance(risk_aversion, Real)
        or not math.isfinite(risk_aversion)
        or not 0 <= risk_aversion <= 1
    ):
        raise ValueError("risk_aversion must be a finite number from 0 to 1")
    risk_aversion = float(risk_aversion)
    if (
        isinstance(tail_probability, bool)
        or not isinstance(tail_probability, Real)
        or not math.isfinite(tail_probability)
        or not 0 < tail_probability <= 1
    ):
        raise ValueError("tail_probability must be a finite number greater than 0 and at most 1")
    tail_probability = float(tail_probability)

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

    raw_draws = np.asarray(benefit_draws)
    if raw_draws.ndim != 2 or raw_draws.dtype.kind not in "iuf":
        raise ValueError("benefit_draws must be a numeric matrix with shape (draws, candidates)")
    draws = raw_draws.astype(float, copy=False)
    if draws.shape[0] < 2:
        raise ValueError("benefit_draws must contain at least two joint draws")
    if draws.shape[1] != len(candidates):
        raise ValueError("benefit_draws column count must match the number of candidates")
    if not np.isfinite(draws).all():
        raise ValueError("benefit_draws must contain only finite values")
    tail_mass = tail_probability * len(draws)
    if tail_mass <= 0 or not math.isfinite(1.0 / tail_mass):
        raise ValueError("tail_probability is too small for the number of benefit draws")
    costs = _numeric_column(candidates, treatment_cost, nonnegative=True)
    with np.errstate(over="ignore", invalid="ignore"):
        net_draws = draws - costs[None, :]
    if not np.isfinite(net_draws).all():
        raise ValueError("benefit and cost draws must produce finite net values")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        candidate_means = net_draws.mean(axis=0)
        maximum_portfolio_magnitudes = np.abs(net_draws).sum(axis=1)
    if not np.isfinite(candidate_means).all() or not np.isfinite(maximum_portfolio_magnitudes).all():
        raise ValueError("benefit draws must permit finite portfolio totals")

    decisions = np.zeros(len(candidates), dtype=np.int8)
    optimality_gap = 0.0
    solver_name = "not run"
    eligible = np.flatnonzero(np.max(net_draws, axis=0) > 0)
    if eligible.size and max_treated > 0:
        active_draws = net_draws[:, eligible]
        active_costs = costs[eligible]
        candidate_count = len(eligible)
        scenario_count = len(active_draws)
        uses_cvar = risk_aversion > 0
        variable_count = candidate_count + (1 + scenario_count if uses_cvar else 0)
        row_indices: list[int] = []
        column_indices: list[int] = []
        coefficients: list[float] = []
        upper_bounds: list[float] = []

        def add_row(terms: list[tuple[int, float]], upper: float) -> None:
            row = len(upper_bounds)
            for column, coefficient in terms:
                if coefficient:
                    row_indices.append(row)
                    column_indices.append(column)
                    coefficients.append(coefficient)
            upper_bounds.append(upper)

        add_row([(index, float(cost)) for index, cost in enumerate(active_costs)], budget)
        add_row([(index, 1.0) for index in range(candidate_count)], float(max_treated))
        if group_codes is not None and max_treated_per_group is not None:
            for code in np.unique(group_codes[eligible]):
                add_row(
                    [
                        (position, 1.0)
                        for position, original in enumerate(eligible)
                        if group_codes[original] == code
                    ],
                    float(max_treated_per_group),
                )

        mean_net = active_draws.mean(axis=0)
        objective = np.zeros(variable_count, dtype=float)
        if uses_cvar:
            eta_position = candidate_count
            excess_start = candidate_count + 1
            objective[:candidate_count] = -(1.0 - risk_aversion) * mean_net
            objective[eta_position] = -risk_aversion
            objective[excess_start:] = (
                risk_aversion / (tail_probability * scenario_count)
            )
            for scenario, row_values in enumerate(active_draws):
                row_terms = [
                    (index, -float(value))
                    for index, value in enumerate(row_values)
                    if value
                ]
                row_terms.extend(
                    [(eta_position, 1.0), (excess_start + scenario, -1.0)]
                )
                add_row(row_terms, 0.0)
        else:
            objective[:] = -mean_net

        matrix = csr_array(
            (coefficients, (row_indices, column_indices)),
            shape=(len(upper_bounds), variable_count),
        )
        lower = np.zeros(variable_count, dtype=float)
        upper = np.ones(variable_count, dtype=float)
        integrality = np.zeros(variable_count, dtype=np.uint8)
        integrality[:candidate_count] = 1
        if uses_cvar:
            lower[candidate_count] = -np.inf
            upper[candidate_count] = np.inf
            upper[candidate_count + 1 :] = np.inf
        result = milp(
            c=objective,
            integrality=integrality,
            bounds=Bounds(lower, upper),
            constraints=LinearConstraint(matrix, -np.inf, upper_bounds),
            options={"presolve": True},
        )
        if result.status != 0 or result.x is None or not np.isfinite(result.x).all():
            raise RuntimeError(
                f"risk-adjusted treatment allocation solver did not reach an optimum: {result.message}"
            )
        active_decisions = np.rint(result.x[:candidate_count]).astype(np.int8)
        selected_positions = eligible[active_decisions == 1]
        exact_cost = sum((Decimal(str(costs[index])) for index in selected_positions), Decimal(0))
        selected_count = len(selected_positions)
        if exact_cost > Decimal(str(budget)) or selected_count > max_treated:
            raise RuntimeError("risk-adjusted treatment solver returned an infeasible solution")
        if group_codes is not None and max_treated_per_group is not None:
            selected_group_codes = group_codes[selected_positions]
            if any(
                np.count_nonzero(selected_group_codes == code) > max_treated_per_group
                for code in np.unique(selected_group_codes)
            ):
                raise RuntimeError("risk-adjusted treatment solver violated a group cap")
        decisions[eligible] = active_decisions
        gap = getattr(result, "mip_gap", None)
        if gap is not None and math.isfinite(float(gap)):
            optimality_gap = float(gap)
        solver_name = "scipy.optimize.milp (HiGHS)"

    with np.errstate(over="ignore", invalid="ignore"):
        portfolio_draws = net_draws @ decisions
    if not np.isfinite(portfolio_draws).all():
        raise RuntimeError("risk-adjusted treatment totals exceed the finite numeric range")
    selected_positions = np.flatnonzero(decisions)
    exact_total_cost = sum(
        (Decimal(str(costs[index])) for index in selected_positions), Decimal(0)
    )
    total_cost = float(exact_total_cost)
    unused_budget = float(max(Decimal(0), Decimal(str(budget)) - exact_total_cost))
    expected_net_benefit = float(portfolio_draws.mean())
    lower_tail_cvar = _lower_tail_cvar(portfolio_draws, tail_probability)
    risk_adjusted_value = (
        (1.0 - risk_aversion) * expected_net_benefit + risk_aversion * lower_tail_cvar
    )
    if not all(
        math.isfinite(value)
        for value in (
            total_cost,
            unused_budget,
            expected_net_benefit,
            lower_tail_cvar,
            risk_adjusted_value,
        )
    ):
        raise RuntimeError("risk-adjusted treatment totals exceed the finite numeric range")
    policy = pd.Series(decisions, index=candidates.index, name="recommended_treatment")
    return RiskAdjustedTreatmentAllocationResult(
        decisions=policy,
        budget=budget,
        max_treated=max_treated,
        group_column=group_column,
        max_treated_per_group=max_treated_per_group,
        treatment_cost=total_cost,
        unused_budget=unused_budget,
        expected_net_benefit=expected_net_benefit,
        lower_tail_cvar=lower_tail_cvar,
        risk_adjusted_value=risk_adjusted_value,
        risk_aversion=risk_aversion,
        tail_probability=tail_probability,
        scenario_count=len(draws),
        optimality_gap=optimality_gap,
        solver=solver_name,
    )
