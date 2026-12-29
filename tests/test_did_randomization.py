from __future__ import annotations

from itertools import combinations

import pandas as pd
import pytest

from dsal.causal.randomization import cluster_randomization_test, did_randomization_test


def _panel(changes: list[float], treated: list[int], *, effect: float = 0.0) -> pd.DataFrame:
    rows = []
    for unit, (change, assignment) in enumerate(zip(changes, treated, strict=True)):
        rows.extend(
            [
                {
                    "unit": unit,
                    "period": 0,
                    "treatment": 0,
                    "outcome": 0.0,
                },
                {
                    "unit": unit,
                    "period": 1,
                    "treatment": assignment,
                    "outcome": change + effect * assignment,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_did_randomization_matches_test_on_unit_level_changes() -> None:
    data = _panel([1, 1, 1, 3, 3, 3], [1, 1, 1, 0, 0, 0])
    changes = pd.DataFrame(
        {
            "unit": range(6),
            "treatment": [1, 1, 1, 0, 0, 0],
            "change": [1, 1, 1, 3, 3, 3],
        }
    )

    result = did_randomization_test(data, "unit", "period", "treatment", "outcome", 0, 1)
    reference = cluster_randomization_test(changes, "treatment", "change", "unit")

    assert result.statistic == pytest.approx(-2.0)
    assert result.p_value == reference.p_value
    assert result.assignments_enumerated == 20
    assert result.treated_clusters == 3
    assert result.control_clusters == 3


def test_sharp_null_adjustment_removes_the_constant_did_effect() -> None:
    baseline = _panel([0, 1, 3, 5, 8, 9], [1, 1, 1, 0, 0, 0])
    treated = _panel([0, 1, 3, 5, 8, 9], [1, 1, 1, 0, 0, 0], effect=2.5)

    baseline_result = did_randomization_test(
        baseline, "unit", "period", "treatment", "outcome", 0, 1
    )
    treated_result = did_randomization_test(
        treated, "unit", "period", "treatment", "outcome", 0, 1, null_effect=2.5
    )

    assert treated_result.statistic == pytest.approx(baseline_result.statistic)
    assert treated_result.p_value == baseline_result.p_value


def test_exact_did_p_values_are_super_uniform_over_fixed_count_assignments() -> None:
    baseline = [0.0, 1.0, 3.0, 5.0, 8.0, 9.0]
    effect = 2.5
    p_values = []
    allocations = list(combinations(range(len(baseline)), 3))
    for selected in allocations:
        treatment = [int(unit in selected) for unit in range(len(baseline))]
        data = _panel(baseline, treatment, effect=effect)
        result = did_randomization_test(
            data,
            "unit",
            "period",
            "treatment",
            "outcome",
            0,
            1,
            null_effect=effect,
        )
        p_values.append(result.p_value)

    for rank, p_value in enumerate(sorted(p_values), start=1):
        assert p_value + 1e-12 >= rank / len(allocations)


def test_did_randomization_preserves_block_assignment_counts() -> None:
    changes = [0.0, 2.0, 7.0, 1.0, 5.0, 9.0]
    assignments = [1, 0, 0, 1, 0, 0]
    block_labels = ["north"] * 3 + ["south"] * 3
    rows = []
    for unit, (change, assignment, block) in enumerate(
        zip(changes, assignments, block_labels, strict=True)
    ):
        rows.extend(
            [
                {"unit": unit, "period": 0, "treatment": 0, "outcome": 0.0, "block": block},
                {
                    "unit": unit,
                    "period": 1,
                    "treatment": assignment,
                    "outcome": change,
                    "block": block,
                },
            ]
        )
    data = pd.DataFrame(rows)

    result = did_randomization_test(
        data, "unit", "period", "treatment", "outcome", 0, 1, block="block"
    )

    assert result.assignments_enumerated == 9
    assert result.blocks == 2
    assert "blocked complete randomization" in result.assignment_mechanism


def test_did_randomization_rejects_block_changes_within_a_unit() -> None:
    data = _panel([0, 1, 3, 5, 8, 9], [1, 1, 1, 0, 0, 0])
    data["block"] = data["unit"].astype(str).where(data["period"] == 0, "other")

    with pytest.raises(ValueError, match="one block across both periods"):
        did_randomization_test(data, "unit", "period", "treatment", "outcome", 0, 1, block="block")


def test_did_randomization_rejects_duplicate_dataframe_columns() -> None:
    data = _panel([0, 1, 3, 5, 8, 9], [1, 1, 1, 0, 0, 0])
    data.insert(1, "period", data["period"], allow_duplicates=True)

    with pytest.raises(ValueError, match="duplicate column names"):
        did_randomization_test(data, "unit", "period", "treatment", "outcome", 0, 1)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda data: data.drop(data.index[-1]), "balanced"),
        (lambda data: pd.concat([data, data.iloc[[0]]]), "exactly one row"),
        (
            lambda data: pd.concat([data, data.assign(period=2, treatment=0)], ignore_index=True),
            "exactly the specified",
        ),
        (
            lambda data: data.assign(treatment=data["treatment"].where(data["period"] != 0, 1)),
            "zero in the pre-period",
        ),
    ],
)
def test_did_randomization_rejects_unsupported_panels(mutate, message: str) -> None:
    data = mutate(_panel([0, 1, 3, 5, 8, 9], [1, 1, 1, 0, 0, 0]))

    with pytest.raises(ValueError, match=message):
        did_randomization_test(data, "unit", "period", "treatment", "outcome", 0, 1)
