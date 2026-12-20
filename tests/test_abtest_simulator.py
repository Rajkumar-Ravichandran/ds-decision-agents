from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest

from dsal.abtest import analysis as an
from dsal.abtest.simulator import FAMILIES, TRUTH, build_scenario, make_specs


@pytest.fixture(scope="module")
def scenarios():
    return {s.spec.family: s for s in map(build_scenario, make_specs(len(FAMILIES)))}


def test_specs_are_balanced_and_deterministic():
    specs = make_specs(45)
    assert Counter(s.family for s in specs) == {f: 5 for f in FAMILIES}
    assert len({s.id for s in specs}) == 45
    a, b = build_scenario(specs[0]), build_scenario(specs[0])
    assert a.users.equals(b.users) and a.brief.to_text() == b.brief.to_text()


def test_truth_labels_and_data_shape(scenarios):
    for family, sc in scenarios.items():
        assert sc.truth.decision == TRUTH[family][0]
        assert sc.truth.decision in sc.truth.acceptable
        assert set(sc.users["variant"]) == {"control", "treatment"}
        assert set(sc.daily["user_id"]) == set(sc.users["user_id"])
        assert {"pre_minutes", "minutes", "latency_ms", "unsubscribed", "assign_day"} <= set(
            sc.users.columns
        )
        assert "Interim note: Day" in sc.brief.to_text()


def test_srm_scenario_fails_chi_square_and_others_pass(scenarios):
    assert an.srm_report(scenarios["srm"])["overall"]["p_value"] < an.SRM_ALPHA
    for family in ("clean_win", "clean_null", "simpsons_paradox"):
        assert an.srm_report(scenarios[family])["min_p_value"] >= an.SRM_ALPHA


def _stratified_scenario(large_segment_treatment: int):
    users = pd.DataFrame(
        {
            "variant": (
                ["treatment"] * large_segment_treatment
                + ["control"] * (9000 - large_segment_treatment)
                + ["treatment"] * 200
                + ["control"] * 800
            ),
            "cohort": ["large"] * 9000 + ["small"] * 1000,
        }
    )
    brief = SimpleNamespace(
        treatment_share=0.5,
        segments=["cohort"],
        allocation_by_segment={"cohort": {"large": 0.8, "small": 0.2}},
    )
    return SimpleNamespace(brief=brief, users=users)


def test_srm_uses_weighted_allocation_for_unequal_strata():
    report = an.srm_report(_stratified_scenario(large_segment_treatment=7200))

    assert report["overall"]["planned_treatment_share"] == pytest.approx(0.74)
    assert report["overall"]["p_value"] > an.SRM_ALPHA
    assert report["min_p_value"] > an.SRM_ALPHA


def test_srm_still_detects_a_broken_stratum_allocation():
    report = an.srm_report(_stratified_scenario(large_segment_treatment=7000))

    assert report["by_segment"]["cohort=large"]["p_value"] < an.SRM_ALPHA
    assert report["min_p_value"] < an.SRM_ALPHA


def test_srm_includes_missing_segment_values():
    users = pd.DataFrame(
        {
            "variant": ["treatment"] * 90
            + ["control"] * 10
            + ["control"] * 500
            + ["treatment"] * 500,
            "cohort": [None] * 100 + ["known"] * 1000,
        }
    )
    brief = SimpleNamespace(
        treatment_share=0.5,
        segments=["cohort"],
        allocation_by_segment={"cohort": {"known": 0.5}},
    )
    report = an.srm_report(SimpleNamespace(brief=brief, users=users))

    missing = report["by_segment"]["cohort=nan"]
    assert missing["n"] == 100
    assert missing["planned_treatment_share"] == pytest.approx(0.5)
    assert missing["observed_treatment_share"] == pytest.approx(0.9)
    assert missing["p_value"] < an.SRM_ALPHA
    assert report["min_p_value"] < an.SRM_ALPHA


def test_clean_win_is_significant_and_clean_null_is_not(scenarios):
    assert an.primary_report(scenarios["clean_win"], "welch")["ci_low"] > 0
    assert an.primary_report(scenarios["clean_loss"], "cuped")["ci_high"] < 0
    null = an.primary_report(scenarios["clean_null"], "cuped")
    assert null["ci_low"] < 0 < null["ci_high"]


def test_simpsons_reverses_within_segments(scenarios):
    seg = an.segment_report(scenarios["simpsons_paradox"], "platform")
    assert seg["aggregate"]["ci_low"] > 0
    assert all(v["diff"] < 0 for v in seg["levels"].values())
    assert seg["stratified"]["ci_high"] < 0
    assert seg["max_treatment_share_gap"] > 0.3


def test_trap_patterns_are_realized(scenarios):
    assert not all(
        g["non_inferior"] for g in an.guardrail_report(scenarios["guardrail_regression"])
    )
    assert an.is_novelty(an.time_report(scenarios["novelty_effect"]))
    p = an.power_report(scenarios["underpowered"])
    assert p["n_per_arm_min"] < p["required_n_per_arm"]
    peek = scenarios["peeking"]
    early = an.time_report(peek)["cumulative"][1:7]
    assert any(look["p_value"] < 0.05 and look["diff"] > 0 for look in early)
    assert an.primary_report(peek, "welch")["p_value"] > 0.05


def test_rules_baseline_matches_truth(scenarios):
    for sc in scenarios.values():
        assert an.rules_decision(an.full_analysis(sc))["decision"] == sc.truth.decision
