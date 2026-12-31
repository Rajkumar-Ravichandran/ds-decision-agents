from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest

from dsal.causal.randomization import (
    bernoulli_cluster_randomization_test,
    bounded_cluster_ate_interval,
    cluster_randomization_test,
)


def test_exact_two_sided_test_enumerates_all_fixed_count_assignments() -> None:
    data = pd.DataFrame(
        {
            "site": ["a", "b", "c", "d"],
            "treatment": [1, 1, 0, 0],
            "outcome": [0.0, 0.0, 2.0, 2.0],
        }
    )

    result = cluster_randomization_test(data, "treatment", "outcome", "site")

    assert result.statistic == pytest.approx(-2.0)
    assert result.p_value == pytest.approx(2 / 6)
    assert result.assignments_enumerated == 6
    assert result.treated_clusters == 2
    assert result.control_clusters == 2
    assert result.to_dict()["method"].startswith("exact fixed-count")
    assert "complete randomization" in result.assignment_mechanism


@pytest.mark.parametrize(
    ("alternative", "expected"),
    [("greater", 1 / 6), ("less", 1.0)],
)
def test_one_sided_alternatives_include_the_observed_assignment(alternative, expected) -> None:
    data = pd.DataFrame(
        {"site": range(4), "treatment": [1, 1, 0, 0], "outcome": [2.0, 2.0, 0.0, 0.0]}
    )

    result = cluster_randomization_test(
        data, "treatment", "outcome", "site", alternative=alternative
    )

    assert result.p_value == pytest.approx(expected)


def test_sharp_null_adjustment_recovers_the_same_randomization_distribution() -> None:
    data = pd.DataFrame(
        {"site": range(4), "treatment": [1, 1, 0, 0], "outcome": [5.0, 5.0, 2.0, 2.0]}
    )

    result = cluster_randomization_test(data, "treatment", "outcome", "site", null_effect=5.0)

    assert result.statistic == pytest.approx(-2.0)
    assert result.p_value == pytest.approx(2 / 6)


def test_exact_p_values_are_super_uniform_over_every_fixed_count_assignment() -> None:
    baseline = np.array([0.0, 1.0, 4.0, 7.0, 7.5, 12.0])
    effect = 2.5
    assignment_space = list(combinations(range(len(baseline)), 3))
    p_values = []

    for treated_indices in assignment_space:
        treatment = np.zeros(len(baseline), dtype=np.int8)
        treatment[list(treated_indices)] = 1
        data = pd.DataFrame(
            {
                "site": np.arange(len(baseline)),
                "treatment": treatment,
                "outcome": baseline + effect * treatment,
            }
        )

        result = cluster_randomization_test(
            data, "treatment", "outcome", "site", null_effect=effect
        )

        assert result.assignments_enumerated == len(assignment_space)
        p_values.append(result.p_value)

    for rank, p_value in enumerate(sorted(p_values), start=1):
        assert p_value + 1e-12 >= rank / len(p_values)


def test_blocked_exact_p_values_preserve_all_within_block_allocations() -> None:
    blocks = {
        "north": ["n1", "n2", "n3"],
        "south": ["s1", "s2", "s3"],
    }
    baseline = {"n1": 0.0, "n2": 2.0, "n3": 7.0, "s1": 1.0, "s2": 5.0, "s3": 9.0}
    allocations = list(product(*(list(combinations(ids, 1)) for ids in blocks.values())))
    p_values = []

    for allocation in allocations:
        treated_ids = {cluster for selected in allocation for cluster in selected}
        data = pd.DataFrame(
            [
                {
                    "site": cluster,
                    "block": block,
                    "treatment": int(cluster in treated_ids),
                    "outcome": baseline[cluster] + 2.5 * int(cluster in treated_ids),
                }
                for block, clusters in blocks.items()
                for cluster in clusters
            ]
        )

        result = cluster_randomization_test(
            data,
            "treatment",
            "outcome",
            "site",
            null_effect=2.5,
            block="block",
        )

        assert result.assignments_enumerated == 9
        assert result.treated_clusters == 2
        assert result.control_clusters == 4
        assert result.block_column == "block"
        assert result.blocks == 2
        assert "fixed treated-cluster counts per block" in result.assignment_mechanism
        p_values.append(result.p_value)

    for rank, p_value in enumerate(sorted(p_values), start=1):
        assert p_value + 1e-12 >= rank / len(p_values)


def test_bounded_cluster_interval_covers_heterogeneous_ate_for_every_assignment() -> None:
    control = np.array([-0.8, -0.2, 0.1, 0.4, 0.7, 0.9])
    effects = np.array([0.9, -0.7, 0.6, -0.4, 0.3, -0.8])
    treated_outcomes = control + effects
    true_effect = float(effects.mean())

    for treated_ids in combinations(range(len(control)), 3):
        treatment = np.zeros(len(control), dtype=np.int8)
        treatment[list(treated_ids)] = 1
        observed = np.where(treatment == 1, treated_outcomes, control)
        data = pd.DataFrame(
            {"site": np.arange(len(control)), "treatment": treatment, "outcome": observed}
        )

        result = bounded_cluster_ate_interval(
            data,
            "treatment",
            "outcome",
            "site",
            outcome_bounds=(-1.0, 1.0),
        )

        assert result.lower <= true_effect <= result.upper
        assert result.confidence_level == pytest.approx(0.95)
        assert result.treated_clusters == result.control_clusters == 3
        assert "cluster-average" in result.estimand


def test_bounded_cluster_interval_uses_equal_cluster_weights() -> None:
    data = pd.DataFrame(
        {
            "site": ["a", "a", "a", "b", "c", "d"],
            "treatment": [1, 1, 1, 1, 0, 0],
            "outcome": [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        }
    )

    result = bounded_cluster_ate_interval(
        data, "treatment", "outcome", "site", outcome_bounds=(-1.0, 2.0)
    )

    assert result.estimate == pytest.approx(1.0)
    assert result.to_dict()["method"].startswith("two-sided Hoeffding")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"outcome_bounds": (1.0, 1.0)}, "less than"),
        ({"outcome_bounds": (-1.0, 1.0), "confidence_level": 1.0}, "between 0 and 1"),
    ],
)
def test_bounded_cluster_interval_rejects_invalid_configuration(overrides, message) -> None:
    data = pd.DataFrame(
        {"site": range(4), "treatment": [1, 1, 0, 0], "outcome": [0.2, 0.3, -0.1, 0.0]}
    )
    options = {"outcome_bounds": (-1.0, 1.0)}
    options.update(overrides)

    with pytest.raises(ValueError, match=message):
        bounded_cluster_ate_interval(data, "treatment", "outcome", "site", **options)


def test_bounded_cluster_interval_rejects_observed_outcome_outside_assumed_bounds() -> None:
    data = pd.DataFrame(
        {"site": range(4), "treatment": [1, 1, 0, 0], "outcome": [0.2, 1.1, -0.1, 0.0]}
    )

    with pytest.raises(ValueError, match="observed cluster means"):
        bounded_cluster_ate_interval(
            data, "treatment", "outcome", "site", outcome_bounds=(-1.0, 1.0)
        )


def test_blocked_test_accepts_matched_pairs_and_applies_assignment_limit() -> None:
    data = pd.DataFrame(
        {
            "site": ["a1", "a2", "b1", "b2"],
            "pair": ["a", "a", "b", "b"],
            "treatment": [1, 0, 1, 0],
            "outcome": [5.0, 0.0, 13.0, 8.0],
        }
    )

    result = cluster_randomization_test(
        data, "treatment", "outcome", "site", null_effect=3.0, block="pair"
    )

    assert result.statistic == pytest.approx(2.0)
    assert result.p_value == pytest.approx(0.5)
    assert result.assignments_enumerated == 4
    with pytest.raises(ValueError, match="needs 4 assignments.*max_assignments=3"):
        cluster_randomization_test(
            data,
            "treatment",
            "outcome",
            "site",
            null_effect=3.0,
            max_assignments=3,
            block="pair",
        )


def test_blocked_test_uses_the_row_weighted_difference_with_unequal_cluster_sizes() -> None:
    data = pd.DataFrame(
        {
            "site": ["a1", "a1", "a2", "b1", "b2", "b2"],
            "block": ["a", "a", "a", "b", "b", "b"],
            "treatment": [1, 1, 0, 1, 0, 0],
            "outcome": [5.0, 7.0, 0.0, 13.0, 8.0, 10.0],
        }
    )

    result = cluster_randomization_test(
        data, "treatment", "outcome", "site", null_effect=3.0, block="block"
    )

    assert result.statistic == pytest.approx(-2 / 3)
    assert result.assignments_enumerated == 4


def test_blocked_test_rejects_clusters_that_cross_blocks() -> None:
    data = pd.DataFrame(
        {
            "site": ["a", "a", "b", "c"],
            "block": ["x", "y", "x", "y"],
            "treatment": [0, 0, 1, 1],
            "outcome": [0.0, 1.0, 2.0, 3.0],
        }
    )

    with pytest.raises(ValueError, match="each cluster must belong to exactly one block"):
        cluster_randomization_test(data, "treatment", "outcome", "site", block="block")


def test_result_is_invariant_to_row_order_and_cluster_labels() -> None:
    data = pd.DataFrame(
        {"site": ["a", "b", "c", "d"], "treatment": [1, 1, 0, 0], "outcome": [0, 0, 2, 2]}
    )
    shuffled = data.iloc[[3, 1, 0, 2]].copy()
    shuffled["site"] = shuffled["site"].map({"a": 90, "b": 12, "c": 3, "d": 41})

    original = cluster_randomization_test(data, "treatment", "outcome", "site")
    permuted = cluster_randomization_test(shuffled, "treatment", "outcome", "site")

    assert permuted.statistic == pytest.approx(original.statistic)
    assert permuted.p_value == pytest.approx(original.p_value)
    assert permuted.assignments_enumerated == original.assignments_enumerated


def test_ties_are_included_as_at_least_as_extreme() -> None:
    data = pd.DataFrame(
        {"site": range(4), "treatment": [1, 1, 0, 0], "outcome": [1.0, 1.0, 1.0, 1.0]}
    )

    result = cluster_randomization_test(data, "treatment", "outcome", "site")

    assert result.statistic == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)


def test_unequal_cluster_sizes_use_row_weighted_difference_in_means() -> None:
    data = pd.DataFrame(
        {
            "site": ["large", "large", "large", "small-a", "small-b"],
            "treatment": [1, 1, 1, 0, 0],
            "outcome": [2.0, 4.0, 3.0, 0.0, 0.0],
        }
    )

    result = cluster_randomization_test(data, "treatment", "outcome", "site")

    assert result.statistic == pytest.approx(3.0)
    assert result.p_value == pytest.approx(1 / 3)
    assert result.assignments_enumerated == 3


def test_rejects_treatment_that_varies_inside_cluster() -> None:
    data = pd.DataFrame(
        {"site": ["a", "a", "b", "b"], "treatment": [1, 0, 0, 0], "outcome": [1, 2, 3, 4]}
    )

    with pytest.raises(ValueError, match="constant within each cluster"):
        cluster_randomization_test(data, "treatment", "outcome", "site")


@pytest.mark.parametrize(
    ("data", "kwargs", "message"),
    [
        (
            pd.DataFrame({"site": [1, 2], "t": [1, 1], "y": [0.0, 1.0]}),
            {},
            "at least one treated and one control cluster",
        ),
        (
            pd.DataFrame({"site": [1, 2, 3, 4], "t": [1, 1, 0, 0], "y": [1, 2, 3, 4]}),
            {"max_assignments": 5},
            "above max_assignments",
        ),
        (
            pd.DataFrame({"site": [1, 2, 3, 4], "t": [1, 1, 0, 0], "y": [1, 2, 3, 4]}),
            {"null_effect": np.nan},
            "null_effect must be finite",
        ),
        (
            pd.DataFrame({"site": [1, 2, 3, 4], "t": [1, 1, 0, 0], "y": [1, 2, 3, 4]}),
            {"null_effect": True},
            "null_effect must be finite",
        ),
        (
            pd.DataFrame({"site": [1, 2, 3, 4], "t": [1, 1, 0, 0], "y": [1, 2, 3, 4]}),
            {"max_assignments": 250_001},
            "must not exceed the safety cap",
        ),
    ],
)
def test_rejects_unsupported_randomization_protocols(data, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        cluster_randomization_test(data, "t", "y", "site", **kwargs)


def test_rejects_non_finite_outcomes() -> None:
    data = pd.DataFrame({"site": [1, 2], "t": [1, 0], "y": [float("inf"), 2.0]})

    with pytest.raises(ValueError, match="finite numeric"):
        cluster_randomization_test(data, "t", "y", "site")


def test_rejects_duplicate_dataframe_columns() -> None:
    data = pd.DataFrame({"site": [1, 2, 3, 4], "t": [1, 1, 0, 0], "y": [1, 2, 3, 4]})
    data.insert(1, "t", data["t"], allow_duplicates=True)

    with pytest.raises(ValueError, match="duplicate column names"):
        cluster_randomization_test(data, "t", "y", "site")


def test_rejects_non_finite_adjusted_outcomes() -> None:
    data = pd.DataFrame({"site": [1, 2, 3, 4], "t": [1, 1, 0, 0], "y": [1e308, 1e308, 1.0, 2.0]})

    with pytest.raises(ValueError, match="adjusted under the sharp null must be finite"):
        cluster_randomization_test(data, "t", "y", "site", null_effect=-1e308)


def test_rejects_non_finite_test_statistics() -> None:
    data = pd.DataFrame(
        {"site": [1, 2, 3, 4], "t": [1, 1, 0, 0], "y": [1e308, 1e308, -1e308, -1e308]}
    )

    with pytest.raises(ValueError, match="test statistics must be finite"):
        cluster_randomization_test(data, "t", "y", "site")


def test_bernoulli_test_weights_all_independent_assignments_by_known_probabilities() -> None:
    probabilities = np.array([0.2, 0.6, 0.8])
    treatment = np.array([1, 0, 1])
    untreated = np.array([2.0, 1.0, 4.0])
    effect = 1.0
    sizes = np.array([1, 2, 3])
    rows = [
        {
            "site": f"site-{index}",
            "treatment": int(treatment[index]),
            "outcome": untreated[index] + effect * treatment[index],
            "probability": probabilities[index],
        }
        for index in range(len(treatment))
        for _ in range(sizes[index])
    ]

    result = bernoulli_cluster_randomization_test(
        pd.DataFrame(rows),
        "treatment",
        "outcome",
        "site",
        "probability",
        null_effect=effect,
    )

    allocations = np.array(
        [[(code >> index) & 1 for index in range(len(treatment))] for code in range(8)]
    )
    candidate_statistics = []
    allocation_probabilities = []
    for allocation in allocations:
        treated_mean = (
            np.sum(sizes * allocation * (untreated + effect) / probabilities) / sizes.sum()
        )
        control_mean = (
            np.sum(sizes * (1 - allocation) * untreated / (1 - probabilities)) / sizes.sum()
        )
        candidate_statistics.append(treated_mean - control_mean)
        allocation_probabilities.append(
            np.prod(np.where(allocation == 1, probabilities, 1 - probabilities))
        )
    observed_code = sum(int(value) << index for index, value in enumerate(treatment))
    observed_statistic = candidate_statistics[observed_code]
    observed_centered = observed_statistic - effect
    expected = sum(
        probability
        for statistic, probability in zip(
            candidate_statistics, allocation_probabilities, strict=True
        )
        if abs(statistic - effect)
        >= abs(observed_centered) - 1e-12 * max(1, abs(observed_centered))
    )
    expected_greater = sum(
        probability
        for statistic, probability in zip(
            candidate_statistics, allocation_probabilities, strict=True
        )
        if statistic - effect >= observed_centered - 1e-12 * max(1, abs(observed_centered))
    )
    expected_less = sum(
        probability
        for statistic, probability in zip(
            candidate_statistics, allocation_probabilities, strict=True
        )
        if statistic - effect <= observed_centered + 1e-12 * max(1, abs(observed_centered))
    )
    greater_result = bernoulli_cluster_randomization_test(
        pd.DataFrame(rows),
        "treatment",
        "outcome",
        "site",
        "probability",
        null_effect=effect,
        alternative="greater",
    )
    less_result = bernoulli_cluster_randomization_test(
        pd.DataFrame(rows),
        "treatment",
        "outcome",
        "site",
        "probability",
        null_effect=effect,
        alternative="less",
    )

    assert result.statistic == pytest.approx(observed_centered)
    assert result.p_value == pytest.approx(expected)
    assert greater_result.p_value == pytest.approx(expected_greater)
    assert less_result.p_value == pytest.approx(expected_less)
    assert result.assignments_enumerated == 8
    assert result.to_dict()["assignment_mechanism"].startswith("independent cluster Bernoulli")


def test_bernoulli_two_sided_test_centers_on_the_candidate_effect() -> None:
    probabilities = np.array([0.2, 0.4, 0.6, 0.8])
    treatment = np.array([1, 1, 0, 0])
    untreated = np.array([0.0, 1.0, 2.0, 5.0])
    effect = 3.0
    sizes = np.array([1, 2, 1, 3])
    rows = [
        {
            "site": f"site-{index}",
            "treatment": int(treatment[index]),
            "outcome": untreated[index] + effect * treatment[index],
            "probability": probabilities[index],
        }
        for index in range(len(treatment))
        for _ in range(sizes[index])
    ]
    result = bernoulli_cluster_randomization_test(
        pd.DataFrame(rows), "treatment", "outcome", "site", "probability", null_effect=effect
    )

    allocations = np.array(
        [[(code >> index) & 1 for index in range(len(treatment))] for code in range(16)]
    )
    statistics = np.array(
        [
            np.sum(
                sizes * allocation * (untreated + effect) / probabilities
                - sizes * (1 - allocation) * untreated / (1 - probabilities)
            )
            / sizes.sum()
            for allocation in allocations
        ]
    )
    allocation_probabilities = np.prod(
        np.where(allocations == 1, probabilities, 1 - probabilities), axis=1
    )
    observed_code = sum(int(value) << index for index, value in enumerate(treatment))
    observed_centered = statistics[observed_code] - effect
    expected = sum(
        probability
        for statistic, probability in zip(statistics, allocation_probabilities, strict=True)
        if abs(statistic - effect)
        >= abs(observed_centered) - 1e-12 * max(1, abs(observed_centered))
    )
    uncentered = sum(
        probability
        for statistic, probability in zip(statistics, allocation_probabilities, strict=True)
        if abs(statistic)
        >= abs(statistics[observed_code])
        - 1e-12 * max(1, abs(statistics[observed_code]))
    )

    assert result.statistic == pytest.approx(observed_centered)
    assert result.p_value == pytest.approx(expected)
    assert expected == pytest.approx(0.1904)
    assert uncentered == pytest.approx(0.568)
    assert result.p_value != pytest.approx(uncentered)


@pytest.mark.parametrize("treatment", [[0, 0, 0], [1, 1, 1]])
def test_bernoulli_test_is_defined_when_observed_assignment_has_one_arm_only(treatment) -> None:
    data = pd.DataFrame(
        {
            "site": ["a", "b", "c"],
            "treatment": treatment,
            "outcome": [1.0, 2.0, 3.0],
            "probability": [0.2, 0.5, 0.8],
        }
    )

    result = bernoulli_cluster_randomization_test(
        data, "treatment", "outcome", "site", "probability"
    )

    assert result.assignments_enumerated == 8
    assert 0 <= result.p_value <= 1


def test_bernoulli_test_p_values_are_super_uniform_over_the_full_design() -> None:
    probabilities = np.array([0.15, 0.35, 0.65, 0.85])
    untreated = np.array([-2.0, 1.0, 3.0, 0.0])
    effect = 1.75
    allocation_probabilities = []
    p_values = []
    for code in range(1 << len(probabilities)):
        treatment = np.array([(code >> index) & 1 for index in range(len(probabilities))])
        data = pd.DataFrame(
            {
                "site": np.arange(len(probabilities)),
                "treatment": treatment,
                "outcome": untreated + effect * treatment,
                "probability": probabilities,
            }
        )
        result = bernoulli_cluster_randomization_test(
            data,
            "treatment",
            "outcome",
            "site",
            "probability",
            null_effect=effect,
        )
        p_values.append(result.p_value)
        allocation_probabilities.append(
            np.prod(np.where(treatment == 1, probabilities, 1 - probabilities))
        )

    for alpha in sorted({0.05, 0.1, 0.25, 0.5, 0.75, 1.0, *p_values}):
        rejection_probability = sum(
            probability
            for p_value, probability in zip(p_values, allocation_probabilities, strict=True)
            if p_value <= alpha + 1e-12
        )
        assert rejection_probability <= alpha + 1e-12


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda data: data.assign(probability=0.0), "strictly between 0 and 1"),
        (
            lambda data: data.assign(
                probability=np.where(data.index == 0, 0.6, data["probability"])
            ),
            "constant within each cluster",
        ),
        (
            lambda data: data.assign(treatment=np.where(data.index == 1, 0, data["treatment"])),
            "constant within each cluster",
        ),
    ],
)
def test_bernoulli_test_rejects_invalid_cluster_design_inputs(change, message) -> None:
    data = pd.DataFrame(
        {
            "site": ["a", "a", "b", "c"],
            "treatment": [1, 1, 0, 1],
            "outcome": [2.0, 2.0, 1.0, 3.0],
            "probability": [0.2, 0.2, 0.5, 0.8],
        }
    )

    with pytest.raises(ValueError, match=message):
        bernoulli_cluster_randomization_test(
            change(data), "treatment", "outcome", "site", "probability"
        )


def test_bernoulli_test_enforces_assignment_enumeration_cap() -> None:
    data = pd.DataFrame(
        {
            "site": range(4),
            "treatment": [1, 1, 0, 0],
            "outcome": [1.0, 2.0, 3.0, 4.0],
            "probability": [0.5] * 4,
        }
    )

    with pytest.raises(ValueError, match="needs 16 assignments.*max_assignments=8"):
        bernoulli_cluster_randomization_test(
            data,
            "treatment",
            "outcome",
            "site",
            "probability",
            max_assignments=8,
        )
