from __future__ import annotations

import itertools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dsal.causal.allocation import allocate_treatment


def test_allocation_maximizes_net_benefit_under_budget_and_capacity() -> None:
    candidates = pd.DataFrame(
        {
            "benefit": [20.0, 12.0, 10.0, 8.0],
            "cost": [12.0, 10.0, 5.0, 4.0],
        },
        index=["a", "b", "c", "d"],
    )

    result = allocate_treatment(
        candidates,
        expected_benefit="benefit",
        treatment_cost="cost",
        budget=14.0,
        max_treated=3,
    )

    assert result.decisions.to_dict() == {"a": 0, "b": 0, "c": 1, "d": 1}
    assert result.expected_benefit == pytest.approx(18.0)
    assert result.treatment_cost == pytest.approx(9.0)
    assert result.expected_net_benefit == pytest.approx(9.0)
    assert result.unused_budget == pytest.approx(5.0)
    assert result.optimality_gap == 0.0
    assert result.solver == "scipy.optimize.milp (HiGHS)"
    json.dumps(result.to_dict(), allow_nan=False)


def test_allocation_matches_exhaustive_oracle_on_small_cases() -> None:
    for seed in range(20):
        rng = np.random.default_rng(seed)
        size = 8
        benefits = rng.uniform(-2.0, 20.0, size=size)
        costs = rng.uniform(0.0, 8.0, size=size)
        budget = float(rng.uniform(0.0, 20.0))
        max_treated = int(rng.integers(0, size + 1))
        candidates = pd.DataFrame({"benefit": benefits, "cost": costs})

        result = allocate_treatment(
            candidates,
            expected_benefit="benefit",
            treatment_cost="cost",
            budget=budget,
            max_treated=max_treated,
        )

        feasible_values = []
        net_benefit = benefits - costs
        for count in range(max_treated + 1):
            for selected in itertools.combinations(range(size), count):
                if sum(costs[i] for i in selected) <= budget and all(
                    net_benefit[i] > 0 for i in selected
                ):
                    feasible_values.append(sum(net_benefit[i] for i in selected))
        assert result.expected_net_benefit == pytest.approx(max(feasible_values), abs=1e-8)
        assert result.treatment_cost <= budget + 1e-8
        assert result.selected_count <= max_treated


def test_allocation_skips_nonpositive_net_benefits_and_preserves_duplicate_index() -> None:
    candidates = pd.DataFrame(
        {"benefit": [5.0, 2.0, 0.0], "cost": [5.0, 3.0, 0.0]},
        index=[7, 7, 9],
    )

    result = allocate_treatment(
        candidates,
        expected_benefit="benefit",
        treatment_cost="cost",
        budget=20.0,
    )

    assert result.decisions.tolist() == [0, 0, 0]
    assert result.decisions.index.tolist() == [7, 7, 9]
    assert result.solver == "not run"
    assert result.expected_net_benefit == 0.0


def test_zero_cost_positive_benefit_can_use_zero_budget() -> None:
    candidates = pd.DataFrame({"benefit": [3.0, 1.0], "cost": [0.0, 0.0]})

    result = allocate_treatment(
        candidates,
        expected_benefit="benefit",
        treatment_cost="cost",
        budget=0.0,
        max_treated=1,
    )

    assert result.decisions.sum() == 1
    assert result.treatment_cost == 0.0
    assert result.expected_net_benefit == pytest.approx(3.0)


def test_decimal_costs_at_budget_boundary_are_accepted() -> None:
    candidates = pd.DataFrame({"benefit": [1.0, 1.0], "cost": [0.1, 0.2]})

    result = allocate_treatment(
        candidates,
        expected_benefit="benefit",
        treatment_cost="cost",
        budget=0.3,
    )

    assert result.decisions.tolist() == [1, 1]
    assert result.treatment_cost == 0.3
    assert result.unused_budget == 0.0


def test_allocation_rejects_solver_result_that_exceeds_budget(monkeypatch) -> None:
    from dsal.causal import allocation

    monkeypatch.setattr(
        allocation,
        "milp",
        lambda **_kwargs: SimpleNamespace(status=0, x=np.array([1.0, 1.0]), message="optimal"),
    )
    candidates = pd.DataFrame({"benefit": [2.0, 2.0], "cost": [0.1, 0.2000000001]})

    with pytest.raises(RuntimeError, match="infeasible solution"):
        allocate_treatment(
            candidates,
            expected_benefit="benefit",
            treatment_cost="cost",
            budget=0.3,
        )


@pytest.mark.parametrize("budget", [True, -1.0, float("nan"), float("inf"), "10"])
def test_allocation_rejects_invalid_budget(budget: object) -> None:
    candidates = pd.DataFrame({"benefit": [2.0], "cost": [1.0]})
    with pytest.raises(ValueError, match="budget must be a finite non-negative number"):
        allocate_treatment(
            candidates, expected_benefit="benefit", treatment_cost="cost", budget=budget
        )


@pytest.mark.parametrize("max_treated", [True, -1, 1.5])
def test_allocation_rejects_invalid_capacity(max_treated: object) -> None:
    candidates = pd.DataFrame({"benefit": [2.0], "cost": [1.0]})
    with pytest.raises(ValueError, match="max_treated must be a non-negative integer"):
        allocate_treatment(
            candidates,
            expected_benefit="benefit",
            treatment_cost="cost",
            budget=1.0,
            max_treated=max_treated,
        )


@pytest.mark.parametrize(
    ("benefits", "costs", "message"),
    [
        ([1.0, float("nan")], [0.0, 0.0], "benefit.*finite numeric values"),
        ([1.0, 2.0], [0.0, -1.0], "cost.*non-negative values"),
        ([1.0, "private-value"], [0.0, 1.0], "benefit.*finite numeric values"),
    ],
)
def test_allocation_rejects_invalid_candidate_values(benefits, costs, message) -> None:
    candidates = pd.DataFrame({"benefit": benefits, "cost": costs})
    with pytest.raises(ValueError, match=message):
        allocate_treatment(candidates, expected_benefit="benefit", treatment_cost="cost", budget=5)


def test_allocation_rejects_missing_or_duplicate_columns() -> None:
    missing = pd.DataFrame({"benefit": [2.0]})
    with pytest.raises(ValueError, match="column 'cost'.*exist exactly once"):
        allocate_treatment(missing, expected_benefit="benefit", treatment_cost="cost", budget=1)

    duplicated = pd.DataFrame([[2.0, 1.0, 1.0]], columns=["benefit", "cost", "cost"])
    with pytest.raises(ValueError, match="column 'cost'.*exist exactly once"):
        allocate_treatment(duplicated, expected_benefit="benefit", treatment_cost="cost", budget=1)


def test_allocation_rejects_boolean_values_in_object_columns() -> None:
    candidates = pd.DataFrame(
        {
            "benefit": pd.Series([True, 4.0], dtype=object),
            "cost": [0.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="benefit.*finite numeric values"):
        allocate_treatment(candidates, expected_benefit="benefit", treatment_cost="cost", budget=2)


def test_allocation_rejects_net_benefit_overflow() -> None:
    candidates = pd.DataFrame({"benefit": [-1e308], "cost": [1e308]})
    with pytest.raises(ValueError, match="finite net benefits"):
        allocate_treatment(candidates, expected_benefit="benefit", treatment_cost="cost", budget=1)


def test_allocation_does_not_mutate_candidate_data() -> None:
    candidates = pd.DataFrame({"benefit": [10.0, 4.0], "cost": [2.0, 1.0]})
    before = candidates.copy(deep=True)
    allocate_treatment(candidates, expected_benefit="benefit", treatment_cost="cost", budget=2)
    pd.testing.assert_frame_equal(candidates, before)
