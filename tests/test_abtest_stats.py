from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from dsal.abtest import stats_tools as st
from dsal.abtest.stats_tools import cluster_randomized_ttest, complete_randomization_test


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    c, t = rng.normal(10, 2, 500), rng.normal(10.4, 3, 300)
    r = st.welch_ttest(c, t, alpha=0.05)
    ref = stats.ttest_ind(t, c, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert r["t"] == pytest.approx(ref.statistic)
    assert r["p_value"] == pytest.approx(ref.pvalue)
    assert (r["ci_low"], r["ci_high"]) == pytest.approx((ci.low, ci.high))
    assert r["relative_lift"] == pytest.approx(r["diff"] / c.mean())


def test_cluster_randomized_ttest_uses_clusters_as_independent_units():
    data = pd.DataFrame(
        {
            "site": ["c1"] * 3 + ["c2"] * 2 + ["t1"] * 4 + ["t2"] * 2,
            "arm": ["control"] * 5 + ["treatment"] * 6,
            "outcome": [0, 0, 3, 1, 1, 2, 2, 2, 2, 5, 5],
        }
    )

    result = cluster_randomized_ttest(data, "outcome", "site", "arm")
    reference = st.welch_ttest(np.array([1.0, 1.0]), np.array([2.0, 5.0]))

    assert result["n_control"] == result["n_treatment"] == 2
    assert result["rows_control"] == 5 and result["rows_treatment"] == 6
    assert result["diff"] == pytest.approx(reference["diff"])
    assert result["se"] == pytest.approx(reference["se"])
    assert result["analysis_unit"] == "cluster"
    assert result["estimand"] == "unweighted difference in mean cluster outcomes"


def test_complete_randomization_test_enumerates_fixed_cluster_assignments():
    data = pd.DataFrame(
        {
            "site": np.repeat(["c1", "c2", "t1", "t2"], 2),
            "arm": np.repeat(["control", "control", "treatment", "treatment"], 2),
            "outcome": np.repeat([0.0, 1.0, 2.0, 3.0], 2),
        }
    )

    result = complete_randomization_test(data, "outcome", "site", "arm")

    assert result["assignments_enumerated"] == 6
    assert result["n_treated_clusters"] == result["n_control_clusters"] == 2
    assert result["diff"] == pytest.approx(2.0)
    assert result["p_value"] == pytest.approx(1 / 3)
    assert "sharp null" in result["null_hypothesis"]
    assert result["estimand"] == "cluster_average"


def test_participant_average_randomization_statistic_is_design_unbiased():
    sizes = [1, 3, 8, 2]
    baseline = [2.0, -1.0, 4.0, 7.0]
    effects = [1.0, 3.0, 2.0, -1.0]
    estimates = []
    cluster_estimates = []
    for treated in combinations(range(4), 2):
        treated_set = set(treated)
        rows = [
            {
                "site": f"site-{site}",
                "arm": "treatment" if site in treated_set else "control",
                "outcome": baseline[site] + (effects[site] if site in treated_set else 0),
            }
            for site in range(4)
            for _ in range(sizes[site])
        ]
        result = complete_randomization_test(
            pd.DataFrame(rows),
            "outcome",
            "site",
            "arm",
            estimand="participant_average",
            treatment_arm="treatment",
        )
        estimates.append(result["diff"])
        cluster_estimates.append(
            complete_randomization_test(
                pd.DataFrame(rows), "outcome", "site", "arm", treatment_arm="treatment"
            )["diff"]
        )
        assert result["n_participants"] == sum(sizes)
        assert result["estimand_statistic"] == (
            "Horvitz-Thompson participant-average treatment effect"
        )

    expected_effect = sum(size * effect for size, effect in zip(sizes, effects, strict=True)) / sum(
        sizes
    )
    assert np.mean(estimates) == pytest.approx(expected_effect)
    assert np.mean(cluster_estimates) == pytest.approx(np.mean(effects))
    assert expected_effect != pytest.approx(np.mean(effects))


def test_participant_average_exact_test_is_super_uniform_under_sharp_null():
    sizes = [1, 3, 8, 2]
    baseline = [2.0, -1.0, 4.0, 7.0]
    p_values = []
    for treated in combinations(range(4), 2):
        treated_set = set(treated)
        rows = [
            {
                "site": f"site-{site}",
                "arm": "treatment" if site in treated_set else "control",
                "outcome": baseline[site],
            }
            for site in range(4)
            for _ in range(sizes[site])
        ]
        p_values.append(
            complete_randomization_test(
                pd.DataFrame(rows),
                "outcome",
                "site",
                "arm",
                estimand="participant_average",
                treatment_arm="treatment",
            )["p_value"]
        )

    for rank, p_value in enumerate(sorted(p_values), start=1):
        assert p_value + 1e-12 >= rank / len(p_values)


def test_blocked_participant_average_uses_assignment_probability_per_block():
    sizes = [1, 2, 6, 9]
    baseline = [2.0, 4.0, -1.0, 3.0]
    effects = [4.0, 1.0, 3.0, -2.0]
    blocks = ["north", "north", "south", "south"]
    estimates = []
    for north, south in product((0, 1), repeat=2):
        treated_set = {north, 2 + south}
        rows = [
            {
                "site": f"site-{site}",
                "block": blocks[site],
                "arm": "treatment" if site in treated_set else "control",
                "outcome": baseline[site] + (effects[site] if site in treated_set else 0),
            }
            for site in range(4)
            for _ in range(sizes[site])
        ]
        result = complete_randomization_test(
            pd.DataFrame(rows),
            "outcome",
            "site",
            "arm",
            block="block",
            estimand="participant_average",
            treatment_arm="treatment",
        )
        estimates.append(result["diff"])

    expected_effect = sum(size * effect for size, effect in zip(sizes, effects, strict=True)) / sum(
        sizes
    )
    assert np.mean(estimates) == pytest.approx(expected_effect)


def test_blocked_participant_average_handles_different_block_probabilities():
    sizes = [1, 2, 5, 7, 9, 12]
    baseline = [2.0, 4.0, -1.0, 3.0, 5.0, -2.0]
    effects = [4.0, 1.0, 3.0, -2.0, 1.5, 2.5]
    blocks = ["north"] * 4 + ["south"] * 2
    estimates = []
    null_p_values = []
    assignments = product(combinations(range(4), 1), combinations(range(4, 6), 1))
    for north, south in assignments:
        treated_set = set(north + south)
        rows = [
            {
                "site": f"site-{site}",
                "block": blocks[site],
                "arm": "treatment" if site in treated_set else "control",
                "outcome": baseline[site] + (effects[site] if site in treated_set else 0),
            }
            for site in range(6)
            for _ in range(sizes[site])
        ]
        result = complete_randomization_test(
            pd.DataFrame(rows),
            "outcome",
            "site",
            "arm",
            block="block",
            estimand="participant_average",
            treatment_arm="treatment",
        )
        estimates.append(result["diff"])
        assert result["treatment_assignment_probability_min"] == pytest.approx(0.25)
        assert result["treatment_assignment_probability_max"] == pytest.approx(0.5)
        null_rows = [
            {
                "site": f"site-{site}",
                "block": blocks[site],
                "arm": "treatment" if site in treated_set else "control",
                "outcome": baseline[site],
            }
            for site in range(6)
            for _ in range(sizes[site])
        ]
        null_p_values.append(
            complete_randomization_test(
                pd.DataFrame(null_rows),
                "outcome",
                "site",
                "arm",
                block="block",
                estimand="participant_average",
                treatment_arm="treatment",
            )["p_value"]
        )

    expected_effect = sum(size * effect for size, effect in zip(sizes, effects, strict=True)) / sum(
        sizes
    )
    assert len(estimates) == 8
    assert np.mean(estimates) == pytest.approx(expected_effect)
    for rank, p_value in enumerate(sorted(null_p_values), start=1):
        assert p_value + 1e-12 >= rank / len(null_p_values)


def test_complete_randomization_rejects_invalid_estimand_and_one_arm_design():
    data = pd.DataFrame(
        {"site": list("abcd"), "arm": ["control"] * 3 + ["treatment"], "outcome": [1, 2, 3, 4]}
    )
    with pytest.raises(ValueError, match="estimand must be"):
        complete_randomization_test(data, "outcome", "site", "arm", estimand="person")
    nonstandard = data.assign(arm=data["arm"].map({"control": "A", "treatment": "B"}))
    with pytest.raises(ValueError, match="set treatment_arm"):
        complete_randomization_test(
            nonstandard,
            "outcome",
            "site",
            "arm",
            estimand="participant_average",
        )
    labeled = complete_randomization_test(
        nonstandard,
        "outcome",
        "site",
        "arm",
        estimand="participant_average",
        treatment_arm="B",
    )
    assert labeled["control_arm"] == "A"
    assert labeled["treatment_arm"] == "B"
    one_arm = data.assign(arm="control")
    with pytest.raises(ValueError, match="exactly two arms"):
        complete_randomization_test(one_arm, "outcome", "site", "arm")


@pytest.mark.parametrize(
    ("arm_values", "treatment_arm"),
    [
        (["treatment", "control", "control", "control"], "treatment"),
        ([1, 0, 0, 0], 1),
    ],
)
def test_standard_arm_labels_keep_effect_direction_when_treatment_rows_come_first(
    arm_values, treatment_arm
):
    data = pd.DataFrame(
        {
            "site": ["treated", "control-1", "control-2", "control-3"],
            "arm": arm_values,
            "outcome": [5.0, 1.0, 2.0, 3.0],
        }
    )

    result = complete_randomization_test(
        data, "outcome", "site", "arm", estimand="participant_average"
    )

    assert result["treatment_arm"] == treatment_arm
    assert result["control_arm"] != treatment_arm


def test_complete_randomization_test_enforces_enumeration_limit():
    data = pd.DataFrame(
        {
            "site": list("abcdef"),
            "arm": ["control"] * 3 + ["treatment"] * 3,
            "outcome": [0, 1, 2, 3, 4, 5],
        }
    )

    with pytest.raises(ValueError, match="above max_assignments=10"):
        complete_randomization_test(data, "outcome", "site", "arm", max_assignments=10)


def test_complete_randomization_test_preserves_treated_counts_within_blocks():
    data = pd.DataFrame(
        {
            "site": ["a1", "a2", "b1", "b2"],
            "block": ["a", "a", "b", "b"],
            "arm": ["control", "treatment", "control", "treatment"],
            "outcome": [0.0, 1.0, 2.0, 4.0],
        }
    )

    result = complete_randomization_test(data, "outcome", "site", "arm", block="block")

    assert result["assignment_design"] == "blocked randomization with fixed treated count per block"
    assert result["n_blocks"] == 2
    assert result["assignments_enumerated"] == 4
    assert result["diff"] == pytest.approx(1.5)
    assert result["p_value"] == pytest.approx(0.5)


def test_blocked_randomization_weights_blocks_by_cluster_count_and_limits_assignments():
    data = pd.DataFrame(
        {
            "site": ["a0", "a1", "b0", "b1", "b2"],
            "block": ["a", "a", "b", "b", "b"],
            "arm": ["control", "treatment", "control", "control", "treatment"],
            "outcome": [0.0, 4.0, 0.0, 0.0, 3.0],
        }
    )

    result = complete_randomization_test(data, "outcome", "site", "arm", block="block")

    assert result["n_blocks"] == 2
    assert result["assignments_enumerated"] == 6
    assert result["diff"] == pytest.approx(3.4)
    assert result["p_value"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match="needs 6 assignments.*max_assignments=5"):
        complete_randomization_test(
            data, "outcome", "site", "arm", block="block", max_assignments=5
        )


def test_complete_randomization_test_rejects_clusters_crossing_blocks():
    data = pd.DataFrame(
        {
            "site": ["a", "a", "b", "c"],
            "block": ["x", "y", "x", "y"],
            "arm": ["control", "control", "treatment", "treatment"],
            "outcome": [0.0, 1.0, 2.0, 3.0],
        }
    )

    with pytest.raises(ValueError, match="exactly one block"):
        complete_randomization_test(data, "outcome", "site", "arm", block="block")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            pd.DataFrame({"site": ["a", "b"], "arm": ["control", "treatment"], "y": [1, 2]}),
            "at least two",
        ),
        (
            pd.DataFrame(
                {
                    "site": ["a", "a", "b", "c"],
                    "arm": ["control", "treatment", "control", "treatment"],
                    "y": [1, 2, 1, 2],
                }
            ),
            "exactly one treatment assignment",
        ),
        (
            pd.DataFrame({"site": ["a", "b", "c", "d"], "arm": ["control"] * 4, "y": [1] * 4}),
            "exactly two arms",
        ),
    ],
)
def test_cluster_randomized_ttest_rejects_invalid_designs(data, message):
    with pytest.raises(ValueError, match=message):
        cluster_randomized_ttest(data, "y", "site", "arm")


def test_welch_rejects_degenerate_and_invalid_samples():
    with pytest.raises(ValueError, match="both arms have zero variance"):
        st.welch_ttest(np.ones(8), np.full(8, 2.0))
    with pytest.raises(ValueError, match="at least two observations"):
        st.welch_ttest(np.array([1.0]), np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match="finite values"):
        st.welch_ttest(np.array([1.0, np.nan]), np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match="alpha"):
        st.welch_ttest(np.array([1.0, 2.0]), np.array([2.0, 3.0]), alpha=1.0)


def test_two_proportion_matches_statsmodels():
    r = st.two_proportion_ztest(200, 10000, 260, 10000)
    z, p = proportions_ztest([260, 200], [10000, 10000])
    ci = confint_proportions_2indep(260, 10000, 200, 10000, method="newcomb")
    assert r["z"] == pytest.approx(z) and r["p_value"] == pytest.approx(p)
    assert r["diff"] == pytest.approx(0.006)
    assert (r["ci_low"], r["ci_high"]) == pytest.approx(ci)


def test_two_proportion_newcombe_interval_stays_informative_at_rate_boundaries():
    all_success = st.two_proportion_ztest(0, 100, 100, 100)
    assert all_success["ci_low"] < all_success["diff"] == all_success["ci_high"]

    no_success = st.two_proportion_ztest(0, 100, 0, 100)
    assert no_success["ci_low"] < 0 < no_success["ci_high"]


@pytest.mark.parametrize(
    "counts",
    [
        (1.5, 10, 4, 10),
        (1, 10.5, 4, 10),
        (1, 10, 4.5, 10),
        (1, 10, 4, 10.5),
        (True, 10, 4, 10),
    ],
)
def test_two_proportion_rejects_non_integer_counts(counts):
    with pytest.raises(ValueError, match="must be integers"):
        st.two_proportion_ztest(*counts)


def test_two_proportion_rejects_invalid_counts_and_alpha():
    with pytest.raises(ValueError, match="at least one observation"):
        st.two_proportion_ztest(0, 0, 1, 1)
    with pytest.raises(ValueError, match="success counts"):
        st.two_proportion_ztest(2, 1, 0, 1)
    with pytest.raises(ValueError, match="alpha"):
        st.two_proportion_ztest(0, 1, 1, 1, alpha=0)


def test_srm_matches_chisquare():
    r = st.srm_test([5200, 4800], [0.5, 0.5])
    ref = stats.chisquare([5200, 4800], [5000, 5000])
    assert r["chi2"] == pytest.approx(ref.statistic) == pytest.approx(16.0)
    assert r["p_value"] == pytest.approx(ref.pvalue)
    assert st.srm_test([3000, 1000], [0.75, 0.25])["chi2"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("observed", "shares", "message"),
    [
        ([1.5, 2], [0.5, 0.5], "non-negative integers"),
        ([True, 2], [0.5, 0.5], "non-negative integers"),
        ([-1, 2], [0.5, 0.5], "non-negative integers"),
        ([0, 0], [0.5, 0.5], "positive total"),
        ([2], [1.0], "length of at least two"),
        ([2, 3], [1.0], "length of at least two"),
        ([2, 3], [0.5, 0.0], "finite positive numbers"),
        ([2, 3], [0.5, float("nan")], "finite positive numbers"),
        ([2, 3], [0.5, float("inf")], "finite positive numbers"),
        ([2, 3], [True, 1.0], "finite positive numbers"),
        ([2, 3], [10**4000, 1.0], "finite positive numbers"),
    ],
)
def test_srm_rejects_invalid_counts_and_shares(observed, shares, message):
    with pytest.raises(ValueError, match=message):
        st.srm_test(observed, shares)


def test_sample_size_and_power_agree_with_statsmodels():
    r = st.required_sample_size(baseline_mean=30, sd=15, mde_relative=0.03, alpha=0.05, power=0.8)
    ref = NormalIndPower().solve_power(effect_size=0.9 / 15, alpha=0.05, power=0.8)
    assert abs(r["n_per_arm"] - ref) <= 1
    assert st.achieved_power(r["n_per_arm"], 30, 15, 0.03, 0.05) == pytest.approx(0.8, abs=0.005)
    assert st.achieved_power(100, 30, 15, 0.03) < 0.1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"baseline_mean": 0, "sd": 2, "mde_relative": 0.1}, "baseline_mean"),
        ({"baseline_mean": 10, "sd": 0, "mde_relative": 0.1}, "sd"),
        ({"baseline_mean": 10, "sd": 2, "mde_relative": 0}, "mde_relative"),
        ({"baseline_mean": 10, "sd": 2, "mde_relative": 0.1, "alpha": 1}, "alpha"),
        ({"baseline_mean": 10, "sd": 2, "mde_relative": 0.1, "power": 1}, "power"),
        ({"baseline_mean": 10, "sd": 2, "mde_relative": float("nan")}, "mde_relative"),
        ({"baseline_mean": 10, "sd": True, "mde_relative": 0.1}, "sd"),
        ({"baseline_mean": 10**4000, "sd": 2, "mde_relative": 0.1}, "baseline_mean"),
    ],
)
def test_sample_size_rejects_invalid_design_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        st.required_sample_size(**kwargs)


@pytest.mark.parametrize(
    ("baseline_mean", "sd", "mde_relative", "message"),
    [
        (1e308, 2, 2, "absolute effect size"),
        (30, 1e308, 0.1, "numeric range"),
        (1e-308, 2, 1e-308, "absolute effect size"),
    ],
)
def test_sample_size_rejects_overflow_and_underflow(baseline_mean, sd, mde_relative, message):
    with pytest.raises(ValueError, match=message):
        st.required_sample_size(baseline_mean, sd, mde_relative)


def test_sample_size_is_at_least_two_per_arm():
    result = st.required_sample_size(30, 1e-100, 0.1)

    assert result["n_per_arm"] == 2


def test_cluster_power_matches_noncentral_t_and_returns_minimal_count():
    result = st.required_clusters_per_arm(50, 10, 0.10, 12, 0.10, power=0.80)
    clusters = result["clusters_per_arm"]
    cluster_sd = 10 * np.sqrt(0.10 + 0.90 / 12)
    df = 2 * clusters - 2
    ncp = 5 / (cluster_sd * np.sqrt(2 / clusters))
    critical = stats.t.ppf(0.975, df)
    reference = stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp)

    assert result["analysis_unit"] == "cluster"
    assert result["estimand"] == "unweighted difference in mean cluster outcomes"
    assert result["total_clusters"] == 2 * clusters
    assert result["total_individuals"] == 2 * clusters * 12
    assert result["design_effect"] == pytest.approx(1 + 11 * 0.10)
    assert result["achieved_power"] == pytest.approx(reference)
    assert result["achieved_power"] >= 0.80
    assert st.achieved_cluster_power(clusters - 1, 50, 10, 0.10, 12, 0.10) < 0.80


def test_cluster_power_responds_to_icc_and_cluster_size():
    low_icc = st.required_clusters_per_arm(50, 10, 0.10, 12, 0.01)
    high_icc = st.required_clusters_per_arm(50, 10, 0.10, 12, 0.30)
    same_icc = st.required_clusters_per_arm(50, 10, 0.10, 12, 0.10)
    larger_clusters = st.required_clusters_per_arm(50, 10, 0.10, 24, 0.10)
    perfect_icc_small = st.required_clusters_per_arm(50, 10, 0.10, 8, 1.0)
    perfect_icc_large = st.required_clusters_per_arm(50, 10, 0.10, 24, 1.0)

    assert high_icc["clusters_per_arm"] > low_icc["clusters_per_arm"]
    assert larger_clusters["clusters_per_arm"] < same_icc["clusters_per_arm"]
    assert perfect_icc_small["clusters_per_arm"] == perfect_icc_large["clusters_per_arm"]


def test_cluster_plan_reports_retention_adjusted_enrollment_without_changing_power():
    complete_case = st.required_clusters_per_arm(50, 10, 0.10, 12, 0.10)
    retained = st.required_clusters_per_arm(
        50, 10, 0.10, 12, 0.10, participant_retention=0.85
    )

    assert retained["clusters_per_arm"] == complete_case["clusters_per_arm"]
    assert retained["achieved_power"] == complete_case["achieved_power"]
    assert retained["cluster_size"] == 12
    assert retained["participant_retention"] == 0.85
    assert retained["enrollment_cluster_size"] == 15
    assert retained["expected_retained_cluster_size"] == pytest.approx(12.75)
    assert retained["total_individuals"] == 2 * retained["clusters_per_arm"] * 12
    assert retained["total_enrollment_individuals"] == 2 * retained["clusters_per_arm"] * 15


@pytest.mark.parametrize("retention", [0, -0.1, 1.01, float("nan"), float("inf"), True])
def test_cluster_plan_rejects_invalid_participant_retention(retention):
    with pytest.raises(ValueError, match="participant_retention"):
        st.required_clusters_per_arm(50, 10, 0.10, 12, 0.10, participant_retention=retention)


def test_cluster_plan_rejects_retention_that_exceeds_enrollment_limit():
    with pytest.raises(st.ClusterPlanningLimitError, match="enrollment cluster size"):
        st.required_clusters_per_arm(50, 10, 0.10, 12, 0.10, participant_retention=1e-9)


def test_cluster_power_sensitivity_reports_each_assumption_and_both_resource_views():
    report = st.cluster_power_sensitivity(50, 10, 0.10, [8, 12, 24], [0.02, 0.10, 0.20])

    assert report["scenario_count"] == 9
    assert [(item["cluster_size"], item["icc"]) for item in report["scenarios"]] == [
        (size, icc) for size in [8, 12, 24] for icc in [0.02, 0.10, 0.20]
    ]
    assert all(item["achieved_power"] >= report["target_power"] for item in report["scenarios"])
    assert report["maximum_cluster_count_scenario"]["clusters_per_arm"] == max(
        item["clusters_per_arm"] for item in report["scenarios"]
    )
    assert report["minimum_participant_count_scenario"]["total_individuals"] == min(
        item["total_individuals"] for item in report["scenarios"]
    )


def test_cluster_power_sensitivity_keeps_feasible_scenarios_when_one_exceeds_limit():
    report = st.cluster_power_sensitivity(
        50, 10, 1e-6, [1, 1_000_000], [0.0, 0.1]
    )

    assert report["scenario_count"] == 4
    assert report["feasible_scenario_count"] == 1
    assert [item["status"] for item in report["scenarios"]].count("exceeds_planning_limit") == 3
    assert report["scenarios"][-2]["status"] == "planned"
    assert report["scenarios"][-1]["status"] == "exceeds_planning_limit"


def test_cluster_power_sensitivity_fails_when_every_scenario_exceeds_limit():
    with pytest.raises(ValueError, match="all scenarios exceed"):
        st.cluster_power_sensitivity(50, 10, 1e-9, [1], [0.0])


@pytest.mark.parametrize(
    ("cluster_sizes", "iccs", "message"),
    [
        ([], [0.1], "cluster_sizes"),
        ([12], [], "iccs"),
        ([12, 12], [0.1], "cluster_sizes must not contain duplicates"),
        ([12], [0.1, 0.1], "iccs must not contain duplicates"),
        ([True], [0.1], "cluster size must be an integer"),
        ([1_000_001], [0.1], "cluster size must be an integer"),
        ([12], [float("nan")], "ICC must be a finite number"),
        (list(range(1, 12)), [0.1], "at most 10 values"),
        ([12], [*([0.1] * 11)], "at most 10 values"),
    ],
)
def test_cluster_power_sensitivity_rejects_invalid_grid(cluster_sizes, iccs, message):
    with pytest.raises(ValueError, match=message):
        st.cluster_power_sensitivity(50, 10, 0.1, cluster_sizes, iccs)


def test_cluster_power_is_calibrated_under_equal_size_normal_random_intercepts():
    plan = st.required_clusters_per_arm(50, 10, 0.10, 12, 0.10, power=0.80)
    clusters = plan["clusters_per_arm"]
    repetitions = 12_000
    rng = np.random.default_rng(3901)
    between_sd = 10 * np.sqrt(0.10)
    within_sd = 10 * np.sqrt(0.90)
    control = rng.normal(0, between_sd, (repetitions, clusters))[:, :, None]
    treatment = rng.normal(5, between_sd, (repetitions, clusters))[:, :, None]
    control += rng.normal(0, within_sd, (repetitions, clusters, 12)).mean(axis=2)[:, :, None]
    treatment += rng.normal(0, within_sd, (repetitions, clusters, 12)).mean(axis=2)[:, :, None]
    control = control[:, :, 0]
    treatment = treatment[:, :, 0]
    means_control = control.mean(axis=1)
    means_treatment = treatment.mean(axis=1)
    var_control = control.var(axis=1, ddof=1)
    var_treatment = treatment.var(axis=1, ddof=1)
    pooled_variance = ((clusters - 1) * var_control + (clusters - 1) * var_treatment) / (
        2 * clusters - 2
    )
    se2 = pooled_variance * (2 / clusters)
    statistic = (means_treatment - means_control) / np.sqrt(se2)
    p_values = 2 * stats.t.sf(np.abs(statistic), 2 * clusters - 2)
    simulated_power = float(np.mean(p_values < 0.05))

    assert simulated_power == pytest.approx(plan["achieved_power"], abs=0.02)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((50, 10, 0.1, 0, 0.1), "cluster_size"),
        ((50, 10, 0.1, True, 0.1), "cluster_size"),
        ((50, 10, 0.1, 1_000_001, 0.1), "cluster_size"),
        ((50, 10, 0.1, 10, -0.1), "icc"),
        ((50, 10, 0.1, 10, 1.1), "icc"),
        ((50, 10, 0.1, 10, float("nan")), "icc"),
        ((50, 10, 0, 10, 0.1), "mde_relative"),
    ],
)
def test_cluster_power_rejects_invalid_design_inputs(args, message):
    with pytest.raises(ValueError, match=message):
        st.required_clusters_per_arm(*args)


@pytest.mark.parametrize("clusters", [True, 1, 2.5, 0, 1_048_577])
def test_achieved_cluster_power_rejects_invalid_cluster_count(clusters):
    with pytest.raises(ValueError, match="clusters_per_arm"):
        st.achieved_cluster_power(clusters, 50, 10, 0.1, 12, 0.1)


@pytest.mark.parametrize("sample_size", [True, 1, 2.5, 0])
def test_achieved_power_rejects_invalid_sample_size(sample_size):
    with pytest.raises(ValueError, match="n_per_arm"):
        st.achieved_power(sample_size, 30, 15, 0.03)


def test_cuped_reduces_variance_and_stays_unbiased():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(30, 10, 2 * n)
    y = x + rng.normal(0, 4, 2 * n)
    y[n:] += 1.0
    r = st.cuped(y[:n], x[:n], y[n:], x[n:])
    plain = st.welch_ttest(y[:n], y[n:])
    assert r["theta"] == pytest.approx(np.polyfit(x, y, 1)[0])
    assert r["se"] < 0.5 * plain["se"]
    assert r["ci_low"] < 1.0 < r["ci_high"]
    assert r["variance_reduction"] == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2, abs=0.02)


def test_cuped_rejects_misaligned_or_constant_covariates():
    with pytest.raises(ValueError, match="match its covariate"):
        st.cuped(np.array([1.0, 2.0]), np.array([1.0]), np.array([2.0, 3.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="non-zero variance"):
        st.cuped(np.array([1.0, 2.0]), np.ones(2), np.array([2.0, 3.0]), np.ones(2))


def test_non_inferiority_and_guardrail_margin():
    c = np.array([100.0, 102, 98, 101, 99] * 200)
    worse = c + 5
    ok = st.guardrail_check(c, c + 0.1, tolerance=0.02, tolerance_type="relative")
    bad = st.guardrail_check(c, worse, tolerance=0.02, tolerance_type="relative")
    assert ok["margin"] == pytest.approx(2.0) and ok["non_inferior"]
    assert bad["degradation"] == pytest.approx(5.0) and not bad["non_inferior"]
    better = st.non_inferiority(c, c + 5, margin=2.0, higher_is_worse=False)
    assert better["degradation"] == pytest.approx(-5.0) and better["non_inferior"]
    b = st.non_inferiority(
        np.r_[np.ones(20), np.zeros(980)], np.r_[np.ones(60), np.zeros(940)], 0.01, binary=True
    )
    assert b["degradation"] == pytest.approx(0.04) and not b["non_inferior"]


@pytest.mark.parametrize(
    ("control", "treatment", "kwargs", "message"),
    [
        ([1.0], [1.0, 2.0], {}, "at least two observations"),
        ([1.0, np.nan], [1.0, 2.0], {}, "finite values"),
        ([1.0, 2.0], [1.0, 2.0], {"alpha": 1.0}, "alpha"),
        ([0.0, 1.0], [0.0, 2.0], {"binary": True}, "zero or one"),
        ([1.0, 2.0], [1.0, 2.0], {"margin": -0.1}, "margin"),
        ([1.0, 2.0], [1.0, 2.0], {"margin": 10**4000}, "margin"),
    ],
)
def test_non_inferiority_rejects_invalid_inputs(control, treatment, kwargs, message):
    with pytest.raises(ValueError, match=message):
        st.non_inferiority(control, treatment, **{"margin": 0.1, **kwargs})


@pytest.mark.parametrize(
    ("tolerance", "tolerance_type", "message"),
    [
        (-0.1, "relative", "tolerance"),
        (float("nan"), "absolute", "tolerance"),
        (10**4000, "absolute", "tolerance"),
        (0.1, "ratio", "tolerance_type"),
    ],
)
def test_guardrail_rejects_invalid_tolerance(tolerance, tolerance_type, message):
    sample = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match=message):
        st.guardrail_check(sample, sample, tolerance, tolerance_type=tolerance_type)


def test_segment_effects_detects_reversal_and_stratifies():
    rows = []
    for seg, base, n_c, n_t in [("hi", 50.0, 100, 300), ("lo", 20.0, 300, 100)]:
        rows += [{"variant": "control", "seg": seg, "y": base + d} for d in (-1, 1) * (n_c // 2)]
        rows += [
            {"variant": "treatment", "seg": seg, "y": base - 2 + d} for d in (-1, 1) * (n_t // 2)
        ]
    r = st.segment_effects(pd.DataFrame(rows), "seg", "y")
    assert r["aggregate"]["diff"] > 0
    assert all(v["diff"] == pytest.approx(-2.0) for v in r["levels"].values())
    assert r["stratified"]["diff"] == pytest.approx(-2.0)
    assert r["all_levels_opposite_sign_to_aggregate"]
    assert r["max_treatment_share_gap"] == pytest.approx(0.5)


def test_segment_effects_renormalizes_weights_and_reports_excluded_levels():
    rows = []
    for variant, values in (("control", [0, 1, 0, 1]), ("treatment", [2, 3, 2, 3])):
        rows.extend({"variant": variant, "seg": "eligible", "y": value} for value in values)
    rows.extend({"variant": "control", "seg": "rare", "y": 0.0} for _ in range(99))
    rows.append({"variant": "treatment", "seg": "rare", "y": 1.0})

    result = st.segment_effects(pd.DataFrame(rows), "seg", "y")

    assert result["stratified"]["diff"] == pytest.approx(2.0)
    assert result["levels"]["eligible"]["weight"] == pytest.approx(1.0)
    assert result["excluded_levels"] == ["rare"]
    assert result["eligible_sample_fraction"] == pytest.approx(8 / 108)


def test_segment_effects_rejects_when_no_level_has_two_users_per_arm():
    frame = pd.DataFrame(
        [
            {"variant": "control", "seg": "rare", "y": 0.0},
            {"variant": "treatment", "seg": "rare", "y": 1.0},
        ]
    )

    with pytest.raises(ValueError, match="no segment level has at least two observations"):
        st.segment_effects(frame, "seg", "y")


def test_effect_over_time_shows_decay():
    rng = np.random.default_rng(2)
    users = np.arange(2000)
    treated = pd.Series(users % 2 == 1, index=users)
    rows = [
        (u, d, 10 + rng.normal() + (5 * np.exp(-d) if treated[u] else 0))
        for u in users
        for d in range(6)
    ]
    daily = pd.DataFrame(rows, columns=["user_id", "day", "minutes"])
    r = st.effect_over_time(daily, treated)
    assert r["by_day"][0]["diff"] == pytest.approx(5, abs=0.3)
    assert abs(r["by_day"][-1]["diff"]) < 0.3
    assert r["split_day"] == 3 and r["late_to_early_ratio"] < 0.2
    assert r["cumulative"][0]["diff"] == pytest.approx(r["by_day"][0]["diff"])
