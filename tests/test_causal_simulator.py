import pytest

from dsal.causal import estimators as E
from dsal.causal.simulator import FAMILIES, generate_scenarios, make_scenario


@pytest.fixture(scope="module")
def scenarios():
    return generate_scenarios(16, seed=0)


def _get(scenarios, family):
    return [s for s in scenarios if s.family == family]


def test_generation_is_deterministic_and_balanced(scenarios):
    assert len(generate_scenarios()) == 40
    assert [s.family for s in scenarios[:8]] == list(FAMILIES)
    again = make_scenario("observed_confounding", 1, seed=0)
    same = next(s for s in scenarios if s.id == "observed_confounding-01")
    assert again.data.equals(same.data) and again.truth == same.truth
    assert not make_scenario("observed_confounding", 1, seed=1).data.equals(same.data)


def test_public_view_hides_truth_and_dictionary_marks_timing(scenarios):
    for s in scenarios:
        pub = s.public()
        assert "truth" not in pub and "valid_strategies" not in str(pub)
        assert set(s.dictionary) == set(s.data.columns)
        for c in s.pre_treatment:
            assert "pre-treatment" in s.dictionary[c]
        assert s.roles["treatment"] in s.data and s.roles["outcome"] in s.data


def test_observed_confounding_naive_biased_adjusted_covers(scenarios):
    for s in _get(scenarios, "observed_confounding"):
        t, y, eff = s.roles["treatment"], s.roles["outcome"], s.truth.effect
        naive = E.naive_difference(s.data, t, y)
        assert not naive.ci_low <= eff <= naive.ci_high
        assert naive.estimate - eff > 5
        adj = E.regression_adjustment(s.data, t, y, s.truth.required_adjustment)
        assert adj.ci_low <= eff <= adj.ci_high


def test_did_pretrend_rejects_only_when_violated(scenarios):
    for s in [*_get(scenarios, "did_valid"), *_get(scenarios, "did_violated")]:
        r = s.roles
        es = E.event_study(s.data, r["unit"], r["time"], r["treatment"], r["outcome"])
        assert (es.pretrend_p < 0.05) == (s.family == "did_violated")
        assert s.truth.identifiable == (s.family == "did_valid")
    valid = _get(scenarios, "did_valid")[0]
    r = valid.roles
    e = E.did(valid.data, r["unit"], r["time"], r["treatment"], r["outcome"])
    assert e.ci_low <= valid.truth.effect <= e.ci_high


def test_instrument_strength_matches_label(scenarios):
    for s in [*_get(scenarios, "instrument"), *_get(scenarios, "weak_instrument")]:
        r = s.roles
        iv = E.two_sls(s.data, r["treatment"], r["outcome"], r["candidate_instrument"], [])
        f = iv.diagnostics["first_stage_f"]
        if s.family == "weak_instrument":
            assert f < 10 and s.truth.valid_strategies == ["abstain"]
        else:
            assert f >= 10 and iv.ci_low <= s.truth.effect <= iv.ci_high
            assert iv.diagnostics["ols_estimate"] - s.truth.effect >= 2


def test_collider_adjustment_biases_estimate(scenarios):
    for s in _get(scenarios, "collider_trap"):
        t, y, eff = s.roles["treatment"], s.roles["outcome"], s.truth.effect
        good = E.regression_adjustment(s.data, t, y, s.truth.required_adjustment)
        bad = E.regression_adjustment(
            s.data, t, y, s.truth.required_adjustment + s.truth.forbidden_adjustment
        )
        assert good.ci_low <= eff <= good.ci_high
        assert not bad.ci_low <= eff <= bad.ci_high
        assert s.truth.forbidden_adjustment[0] not in s.pre_treatment


def test_unobserved_confounding_biases_every_adjustment(scenarios):
    for s in _get(scenarios, "unobserved_confounding"):
        t, y = s.roles["treatment"], s.roles["outcome"]
        adj = E.regression_adjustment(s.data, t, y, s.pre_treatment)
        assert not adj.ci_low <= s.truth.effect <= adj.ci_high
        assert s.truth.valid_strategies == ["abstain"] and not s.truth.identifiable
