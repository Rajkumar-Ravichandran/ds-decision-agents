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


def test_group_cap_selects_best_feasible_candidate_per_group() -> None:
    candidates = pd.DataFrame(
        {
            "benefit": [15.0, 10.0, 10.0, 8.0],
            "cost": [6.0, 2.0, 3.0, 2.0],
            "segment": ["A", "A", "B", "B"],
        },
        index=["a-expensive", "a-value", "b-value", "b-lower"],
    )

    result = allocate_treatment(
        candidates,
        expected_benefit="benefit",
        treatment_cost="cost",
        budget=5.0,
        max_treated=2,
        group_column="segment",
        max_treated_per_group=1,
    )

    assert result.decisions.to_dict() == {
        "a-expensive": 0,
        "a-value": 1,
        "b-value": 1,
        "b-lower": 0,
    }
    assert result.selected_count == 2
    assert result.treatment_cost == pytest.approx(5.0)
    assert result.expected_net_benefit == pytest.approx(15.0)
    assert result.to_dict()["group_column"] == "segment"
    assert result.to_dict()["max_treated_per_group"] == 1


def test_group_cap_matches_exhaustive_oracle_on_small_cases() -> None:
    groups = np.array(["A", "A", "B", "B", "C", "C", "C"])
    for seed in range(16):
        rng = np.random.default_rng(100 + seed)
        benefits = rng.uniform(-2.0, 20.0, size=len(groups))
        costs = rng.uniform(0.0, 8.0, size=len(groups))
        budget = float(rng.uniform(0.0, 20.0))
        max_treated = int(rng.integers(0, len(groups) + 1))
        per_group_cap = int(rng.integers(0, 4))
        candidates = pd.DataFrame({"benefit": benefits, "cost": costs, "segment": groups})

        result = allocate_treatment(
            candidates,
            expected_benefit="benefit",
            treatment_cost="cost",
            budget=budget,
            max_treated=max_treated,
            group_column="segment",
            max_treated_per_group=per_group_cap,
        )

        net_benefit = benefits - costs
        feasible_values = [0.0]
        for count in range(1, max_treated + 1):
            for selected in itertools.combinations(range(len(groups)), count):
                if sum(costs[index] for index in selected) > budget:
                    continue
                if any(net_benefit[index] <= 0 for index in selected):
                    continue
                if any(
                    sum(groups[index] == group for index in selected) > per_group_cap
                    for group in np.unique(groups)
                ):
                    continue
                feasible_values.append(sum(net_benefit[index] for index in selected))

        assert result.expected_net_benefit == pytest.approx(max(feasible_values), abs=1e-8)
        assert result.treatment_cost <= budget + 1e-8
        assert result.selected_count <= max_treated
        assert all(
            result.decisions.iloc[np.flatnonzero(groups == group)].sum() <= per_group_cap
            for group in np.unique(groups)
        )


def test_zero_group_cap_selects_no_candidates() -> None:
    candidates = pd.DataFrame({"benefit": [9.0, 8.0], "cost": [1.0, 1.0], "segment": ["A", "B"]})

    result = allocate_treatment(
        candidates,
        expected_benefit="benefit",
        treatment_cost="cost",
        budget=10.0,
        group_column="segment",
        max_treated_per_group=0,
    )

    assert result.decisions.tolist() == [0, 0]
    assert result.selected_count == 0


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


def test_allocation_rejects_solver_result_that_exceeds_group_cap(monkeypatch) -> None:
    from dsal.causal import allocation

    monkeypatch.setattr(
        allocation,
        "milp",
        lambda **_kwargs: SimpleNamespace(status=0, x=np.array([1.0, 1.0]), message="optimal"),
    )
    candidates = pd.DataFrame({"benefit": [4.0, 3.0], "cost": [1.0, 1.0], "segment": ["A", "A"]})

    with pytest.raises(RuntimeError, match="group-infeasible solution"):
        allocate_treatment(
            candidates,
            expected_benefit="benefit",
            treatment_cost="cost",
            budget=10.0,
            group_column="segment",
            max_treated_per_group=1,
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


@pytest.mark.parametrize(
    ("group_column", "max_treated_per_group"),
    [("segment", None), (None, 1)],
)
def test_group_cap_arguments_must_be_supplied_together(
    group_column: str | None, max_treated_per_group: int | None
) -> None:
    candidates = pd.DataFrame({"benefit": [2.0], "cost": [1.0], "segment": ["A"]})

    with pytest.raises(
        ValueError, match="group_column and max_treated_per_group must be supplied together"
    ):
        allocate_treatment(
            candidates,
            expected_benefit="benefit",
            treatment_cost="cost",
            budget=1.0,
            group_column=group_column,
            max_treated_per_group=max_treated_per_group,
        )


@pytest.mark.parametrize(
    ("candidates", "group_column", "message"),
    [
        (
            pd.DataFrame({"benefit": [2.0], "cost": [1.0]}),
            "segment",
            "column 'segment'.*exist exactly once",
        ),
        (
            pd.DataFrame(
                [[2.0, 1.0, "A", "B"]],
                columns=["benefit", "cost", "segment", "segment"],
            ),
            "segment",
            "column 'segment'.*exist exactly once",
        ),
        (
            pd.DataFrame({"benefit": [2.0, 3.0], "cost": [1.0, 1.0], "segment": ["A", None]}),
            "segment",
            "group column 'segment'.*missing values",
        ),
    ],
)
def test_group_cap_rejects_missing_duplicate_or_missing_values(
    candidates: pd.DataFrame, group_column: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        allocate_treatment(
            candidates,
            expected_benefit="benefit",
            treatment_cost="cost",
            budget=10.0,
            group_column=group_column,
            max_treated_per_group=1,
        )


@pytest.mark.parametrize("cap", [True, -1, 1.5, "2"])
def test_group_cap_rejects_invalid_capacity(cap: object) -> None:
    candidates = pd.DataFrame({"benefit": [2.0], "cost": [1.0], "segment": ["A"]})

    with pytest.raises(ValueError, match="max_treated_per_group must be a non-negative integer"):
        allocate_treatment(
            candidates,
            expected_benefit="benefit",
            treatment_cost="cost",
            budget=1.0,
            group_column="segment",
            max_treated_per_group=cap,
        )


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
