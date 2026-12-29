from __future__ import annotations

import itertools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dsal.causal.allocation import allocate_treatment, allocate_treatment_risk_adjusted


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


def test_risk_adjusted_allocation_can_trade_mean_for_downside_protection() -> None:
    candidates = pd.DataFrame({"cost": [0.0, 0.0]}, index=["volatile", "stable"])
    draws = np.array([[100.0, 40.0], [0.0, 40.0]])

    mean_plan = allocate_treatment_risk_adjusted(
        candidates,
        benefit_draws=draws,
        treatment_cost="cost",
        budget=0,
        max_treated=1,
        risk_aversion=0,
        tail_probability=0.5,
    )
    downside_plan = allocate_treatment_risk_adjusted(
        candidates,
        benefit_draws=draws,
        treatment_cost="cost",
        budget=0,
        max_treated=1,
        risk_aversion=1,
        tail_probability=0.5,
    )

    assert mean_plan.decisions.tolist() == [1, 0]
    assert mean_plan.expected_net_benefit == pytest.approx(50)
    assert mean_plan.lower_tail_cvar == pytest.approx(0)
    assert downside_plan.decisions.tolist() == [0, 1]
    assert downside_plan.expected_net_benefit == pytest.approx(40)
    assert downside_plan.lower_tail_cvar == pytest.approx(40)
    assert downside_plan.risk_adjusted_value == pytest.approx(40)
    assert downside_plan.treatment_cost == 0
    assert downside_plan.unused_budget == 0
    json.dumps(downside_plan.to_dict(), allow_nan=False)


def test_risk_adjusted_allocation_matches_exhaustive_oracle_with_group_caps() -> None:
    rng = np.random.default_rng(807)
    draws = rng.normal(loc=5, scale=8, size=(8, 6))
    costs = np.array([2.0, 1.0, 3.0, 2.0, 1.0, 4.0])
    groups = np.array(["A", "A", "B", "B", "C", "C"])
    budget = 8.0
    max_treated = 4
    group_cap = 2
    risk_aversion = 0.65
    tail_probability = 0.25
    candidates = pd.DataFrame({"cost": costs, "group": groups})

    result = allocate_treatment_risk_adjusted(
        candidates,
        benefit_draws=draws,
        treatment_cost="cost",
        budget=budget,
        max_treated=max_treated,
        group_column="group",
        max_treated_per_group=group_cap,
        risk_aversion=risk_aversion,
        tail_probability=tail_probability,
    )

    feasible_scores = []
    for count in range(max_treated + 1):
        for selected in itertools.combinations(range(len(costs)), count):
            if sum(costs[index] for index in selected) > budget:
                continue
            if any(sum(groups[index] == group for index in selected) > group_cap for group in groups):
                continue
            portfolio = (draws[:, selected] - costs[list(selected)]).sum(axis=1)
            mean = float(portfolio.mean())
            tail_count = tail_probability * len(portfolio)
            ordered = np.sort(portfolio)
            whole = int(tail_count)
            cvar = (ordered[:whole].sum() + (tail_count - whole) * ordered[whole]) / tail_count
            feasible_scores.append((1 - risk_aversion) * mean + risk_aversion * cvar)

    assert result.risk_adjusted_value == pytest.approx(max(feasible_scores), abs=1e-8)
    selected_mask = result.decisions.to_numpy(dtype=bool)
    realized_net = (draws[:, selected_mask] - costs[selected_mask]).sum(axis=1)
    assert result.expected_net_benefit == pytest.approx(float(realized_net.mean()))
    assert float(result.decisions.to_numpy() @ costs) <= budget


def test_risk_adjusted_mean_mode_matches_expected_benefit_allocator() -> None:
    candidates = pd.DataFrame(
        {"cost": [2.0, 1.0, 3.0], "benefit": [7.0, 4.0, 8.0]}
    )
    draws = np.repeat(candidates["benefit"].to_numpy()[None, :], repeats=4, axis=0)
    expected = allocate_treatment(
        candidates,
        expected_benefit="benefit",
        treatment_cost="cost",
        budget=4,
        max_treated=2,
    )
    actual = allocate_treatment_risk_adjusted(
        candidates,
        benefit_draws=draws,
        treatment_cost="cost",
        budget=4,
        max_treated=2,
        risk_aversion=0,
    )
    assert actual.decisions.tolist() == expected.decisions.tolist()
    assert actual.expected_net_benefit == pytest.approx(expected.expected_net_benefit)


def test_risk_adjusted_cvar_uses_fractional_boundary_weight() -> None:
    candidates = pd.DataFrame({"cost": [0.0]})
    result = allocate_treatment_risk_adjusted(
        candidates,
        benefit_draws=np.array([[1.0], [2.0], [3.0], [4.0]]),
        treatment_cost="cost",
        budget=0,
        risk_aversion=1,
        tail_probability=0.375,
    )
    assert result.decisions.tolist() == [1]
    assert result.lower_tail_cvar == pytest.approx(4 / 3)


@pytest.mark.parametrize(
    ("draws", "message"),
    [
        (np.array([1.0, 2.0]), "numeric matrix"),
        (np.array([[1.0], [2.0]]), "column count"),
        (np.array([[1.0, np.nan], [2.0, 3.0]]), "finite values"),
        (np.array([[True, False], [False, True]]), "numeric matrix"),
    ],
)
def test_risk_adjusted_allocation_rejects_invalid_draws(draws: np.ndarray, message: str) -> None:
    candidates = pd.DataFrame({"cost": [0.0, 0.0]})
    with pytest.raises(ValueError, match=message):
        allocate_treatment_risk_adjusted(
            candidates, benefit_draws=draws, treatment_cost="cost", budget=1
        )


@pytest.mark.parametrize(
    ("risk_aversion", "tail_probability"),
    [(True, 0.1), (1.1, 0.1), (0.5, 0), (0.5, 1.1)],
)
def test_risk_adjusted_allocation_validates_risk_parameters(
    risk_aversion: object, tail_probability: object
) -> None:
    candidates = pd.DataFrame({"cost": [0.0]})
    with pytest.raises(ValueError, match="risk_aversion|tail_probability"):
        allocate_treatment_risk_adjusted(
            candidates,
            benefit_draws=np.array([[1.0], [2.0]]),
            treatment_cost="cost",
            budget=1,
            risk_aversion=risk_aversion,
            tail_probability=tail_probability,
        )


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
