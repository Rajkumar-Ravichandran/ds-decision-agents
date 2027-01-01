import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.sandbox.regression.gmm import IV2SLS
from typer.testing import CliRunner

from dsal.causal import estimators as E
from dsal.causal.agent import (
    SYSTEM,
    CausalTools,
    Conclusion,
    conclude_tool,
    run_baseline,
    run_causal_agent,
    system_prompt,
    user_prompt,
)
from dsal.causal.evaluate import read_results, run_causal_eval, score_conclusion
from dsal.causal.simulator import (
    FAMILIES,
    HARD_FAMILIES,
    Truth,
    generate_scenarios,
    make_scenario,
)
from dsal.decide_cli import app
from dsal.llm import FakeModel
from dsal.testing import call

ORIGINAL_TRUTH_FIELDS = (
    "effect",
    "estimand",
    "identifiable",
    "valid_strategies",
    "required_adjustment",
    "forbidden_adjustment",
)


@pytest.fixture(scope="module")
def hard():
    return generate_scenarios(40, seed=0, tier="hard")


def _get(scenarios, family):
    return [s for s in scenarios if s.family == family]


def _covers(e, value):
    return e.ci_low <= value <= e.ci_high


def _sub(df, subgroup):
    return df[df[subgroup["column"]] == subgroup["value"]]


# --- the standard tier is untouched -------------------------------------------------------------


def test_standard_scenarios_are_byte_identical_to_the_original_generator():
    h = hashlib.sha256()
    for s in generate_scenarios(40, 0):
        h.update(s.id.encode())
        h.update(s.data.to_csv(index=False).encode())
        truth = {k: getattr(s.truth, k) for k in ORIGINAL_TRUTH_FIELDS}
        h.update(json.dumps(truth, sort_keys=True).encode())
        h.update(json.dumps(s.public(), sort_keys=True, default=str).encode())
    assert h.hexdigest() == "e2db182a6e663a72e8f923ed9940f88cadc8dda2bb4ba25f6cdf1c180761d08b"
    assert [s.id for s in generate_scenarios()] == [
        s.id for s in generate_scenarios(40, 0, "standard")
    ]


def test_standard_prompt_and_tool_schema_are_stable_with_optional_calibration():
    sc = make_scenario("did_valid", 0)
    specs = [t.spec() for t in CausalTools(sc).tools()] + [conclude_tool().spec()]
    text = system_prompt(sc) + user_prompt(sc) + json.dumps(specs, sort_keys=True)
    assert system_prompt(sc) == SYSTEM
    assert (
        hashlib.sha256(text.encode()).hexdigest()
        == "b897a29ee2967037babf3c3e1a2574fb8380ecde55733a57006b9787efbe519b"
    )


# --- generation ---------------------------------------------------------------------------------


def test_hard_generation_is_deterministic_balanced_and_disjoint(hard):
    assert len(hard) == 40
    assert [s.family for s in hard[:8]] == list(HARD_FAMILIES)
    assert all(s.tier == "hard" for s in hard)
    again = make_scenario("pretrend_subgroup", 2, seed=0)
    same = next(s for s in hard if s.id == "pretrend_subgroup-02")
    assert again.data.equals(same.data) and again.truth == same.truth
    assert not make_scenario("pretrend_subgroup", 2, seed=1).data.equals(same.data)
    both = generate_scenarios(32, 0, "all")
    assert [s.family for s in both[:16]] == [*FAMILIES, *HARD_FAMILIES]
    with pytest.raises(ValueError, match="tier"):
        generate_scenarios(4, 0, "expert")


def test_hard_public_view_hides_timing_list_and_truth(hard):
    for s in hard:
        pub = s.public()
        assert "pre_treatment" not in pub and "truth" not in pub
        assert "valid_strategies" not in str(pub) and "required_subgroup" not in str(pub)
        assert set(s.dictionary) == set(s.data.columns)
        assert "(pre-treatment)" not in json.dumps(s.dictionary)
        assert set(s.pre_treatment) <= set(pub["candidate_covariates"])
        assert s.listed_covariates() == pub["candidate_covariates"]


# --- truth sanity: the naive approach is wrong; the intended one recovers the truth -------------


def test_ambiguous_narrative_dictionary_detail_decides(hard):
    for s in _get(hard, "ambiguous_narrative"):
        t, y, T = s.roles["treatment"], s.roles["outcome"], s.truth
        everything = E.regression_adjustment(s.data, t, y, s.candidate_covariates())
        recorded_pre = E.regression_adjustment(
            s.data, t, y, ["prior_spend", "tenure_months", "sessions_prior_30d"]
        )
        intended = E.regression_adjustment(s.data, t, y, T.required_adjustment)
        assert _covers(intended, T.effect)
        if T.forbidden_adjustment:
            assert "after launch" in s.dictionary["account_health_score"]
            assert not _covers(everything, T.effect)
        else:
            assert "before launch" in s.dictionary["account_health_score"]
            assert not _covers(recorded_pre, T.effect)


def test_competing_instruments_strongest_is_invalid_and_diagnostics_show_it(hard):
    for s in _get(hard, "competing_instruments"):
        t, y, T = s.roles["treatment"], s.roles["outcome"], s.truth
        (good,) = T.valid_instruments
        bad = next(v for k, v in s.roles.items() if k.startswith("candidate_inst") and v != good)
        diag = E.instrument_diagnostics(
            s.data, t, y, [good, bad], [], ["prior_spend", "tenure_months", "sessions_prior_30d"]
        )
        by = {d["instrument"]: d for d in diag["instruments"]}
        assert by[bad]["first_stage_f"] > by[good]["first_stage_f"] >= 10
        assert diag["overidentification"]["p_value"] < 0.05
        assert by[bad]["balance"]["p_value"] < 0.001
        assert not _covers(E.two_sls(s.data, t, y, bad, []), T.effect)
        assert _covers(E.two_sls(s.data, t, y, good, []), T.effect)
        assert _covers(E.regression_adjustment(s.data, t, y, s.pre_treatment), T.effect) is False


def test_conditional_instrument_valid_only_given_tier(hard):
    for s in _get(hard, "conditional_instrument"):
        t, y, T = s.roles["treatment"], s.roles["outcome"], s.truth
        z = T.valid_instruments[0]
        assert not _covers(E.two_sls(s.data, t, y, z, []), T.effect)
        valid = E.two_sls(s.data, t, y, z, T.required_adjustment)
        assert _covers(valid, T.effect) and valid.diagnostics["first_stage_f"] >= 10
        check = ["prior_spend", "tenure_months", "sessions_prior_30d"]
        assert E.instrument_balance(s.data, z, [], check)["p_value"] < 0.001


def test_pretrend_last_period_story_decides(hard):
    for s in _get(hard, "pretrend_last_period"):
        r, T = s.roles, s.truth
        args = (r["unit"], r["time"], r["treatment"], r["outcome"])
        window = s.data[s.data[r["time"]] != 5]
        assert E.event_study(s.data, *args).pretrend_p < 0.05
        assert E.event_study(window, *args).pretrend_p >= 0.05
        if T.identifiable:
            assert T.required_excluded_periods == [5] and "partly shut" in s.context
            assert not _covers(E.did(s.data, *args), T.effect)
            assert _covers(E.did(window, *args), T.effect)
        else:
            assert "partly shut" not in s.context
            assert not _covers(E.did(window, *args), T.effect)


def test_pretrend_subgroup_restriction_recovers_effect(hard):
    for s in _get(hard, "pretrend_subgroup"):
        r, T = s.roles, s.truth
        args = (r["unit"], r["time"], r["treatment"], r["outcome"])
        good = _sub(s.data, T.required_subgroup)
        other = s.data[s.data[T.required_subgroup["column"]] != T.required_subgroup["value"]]
        assert E.event_study(s.data, *args).pretrend_p < 0.05
        assert E.event_study(other, *args).pretrend_p < 0.05
        assert E.event_study(good, *args).pretrend_p >= 0.05
        assert not _covers(E.did(s.data, *args), T.effect)
        assert _covers(E.did(good, *args), T.effect)
        assert T.estimand == "ATT_subgroup"


def test_staggered_adoption_twfe_biased_group_time_did_recovers(hard):
    for s in _get(hard, "staggered_adoption"):
        r, T = s.roles, s.truth
        args = (r["unit"], r["time"], r["treatment"], r["outcome"])
        with pytest.raises(ValueError, match="Staggered"):
            E.did(s.data, *args)
        twfe = E.did(s.data, *args, allow_staggered=True)
        assert twfe.diagnostics["first_treated_periods"] == [3, 5, 7]
        assert not _covers(twfe, T.effect) and twfe.estimate < T.effect
        assert _covers(E.staggered_did(s.data, *args), T.effect)


def test_overlap_failure_restriction_or_abstention(hard):
    for s in _get(hard, "overlap_failure"):
        t, y, T = s.roles["treatment"], s.roles["outcome"], s.truth
        seg = s.data["enterprise_account"] == 1
        assert s.data.loc[seg, t].mean() > 0.98
        naive = E.regression_adjustment(s.data, t, y, s.candidate_covariates())
        assert not _covers(naive, T.details["ate_all_customers"])
        rest = s.data[~seg]
        restricted = E.regression_adjustment(rest, t, y, ["prior_spend", "tenure_months"])
        if T.identifiable:
            assert T.required_subgroup == {"column": "enterprise_account", "value": 0}
            assert _covers(restricted, T.effect) and "non-enterprise" in s.context
        else:
            assert "whole customer base" in s.context and T.valid_strategies == ["abstain"]


def test_mediator_adjustment_recovers_only_the_direct_effect(hard):
    for s in _get(hard, "mediator_trap"):
        t, y, T = s.roles["treatment"], s.roles["outcome"], s.truth
        med = T.forbidden_adjustment[0]
        bad = E.regression_adjustment(s.data, t, y, [*T.required_adjustment, med])
        assert not _covers(bad, T.effect)
        if T.required_adjustment:
            # Given tenure (which also drives usage), adjusting for usage isolates the direct path.
            assert abs(bad.estimate - T.details["direct_effect"]) < 3 * bad.se
        assert _covers(E.regression_adjustment(s.data, t, y, T.required_adjustment), T.effect)
        assert "total effect" in s.context


# --- estimators ---------------------------------------------------------------------------------


def _staggered_panel(seed=0, units=200, periods=8, noise=1.0):
    rng = np.random.default_rng(seed)
    cohort = rng.choice([0, 2, 4, 6], size=units, p=[0.4, 0.2, 0.2, 0.2])
    u = np.repeat(np.arange(units), periods)
    p = np.tile(np.arange(periods), units)
    g = cohort[u]
    d = ((g > 0) & (p >= g)).astype(int)
    effect = d * (np.where(g == 2, 6.0, np.where(g == 4, 3.0, 1.0)) + 1.5 * (p - g))
    y = rng.normal(size=units)[u] * 4 + 0.7 * p + effect + rng.normal(0, noise, len(u))
    return pd.DataFrame({"u": u, "p": p, "d": d, "y": y, "g": g}), float(effect[d == 1].mean())


def test_twfe_with_staggered_adoption_matches_statsmodels():
    df, _ = _staggered_panel()
    e = E.did(df, "u", "p", "d", "y", allow_staggered=True)
    ref = smf.ols("y ~ d + C(u) + C(p)", df).fit(cov_type="cluster", cov_kwds={"groups": df.u})
    assert e.estimate == pytest.approx(ref.params["d"])
    assert e.se == pytest.approx(ref.bse["d"])


def test_staggered_did_matches_manual_group_time_means_and_recovers_truth():
    df, truth = _staggered_panel()
    e = E.staggered_did(df, "u", "p", "d", "y")
    wide = df.pivot(index="u", columns="p", values="y")
    g = df.groupby("u")["g"].first()
    never = wide[g == 0]
    cell = next(c for c in e.diagnostics["group_time"] if c["cohort"] == 4 and c["period"] == 6)
    dg = wide[g == 4][6] - wide[g == 4][3]
    dc = never[6] - never[3]
    assert cell["att"] == pytest.approx(dg.mean() - dc.mean(), abs=1e-4)
    assert cell["se"] == pytest.approx(np.sqrt(dg.var() / len(dg) + dc.var() / len(dc)), abs=1e-4)
    post = [c for c in e.diagnostics["group_time"] if c["post"]]
    sizes = {c["cohort"]: c["n_units"] for c in e.diagnostics["cohorts"]}
    weighted = sum(sizes[c["cohort"]] * c["att"] for c in post) / sum(
        sizes[c["cohort"]] for c in post
    )
    assert e.estimate == pytest.approx(weighted, abs=1e-3)
    assert abs(e.estimate - truth) < 3 * e.se
    assert not _covers(E.did(df, "u", "p", "d", "y", allow_staggered=True), truth)
    pre = [c for c in e.diagnostics["event_time"] if c["event_time"] < 0]
    assert pre and all(abs(c["att"]) < 4 * c["se"] for c in pre)


def test_staggered_did_is_invariant_to_nonconsecutive_numeric_period_labels():
    df, _ = _staggered_panel(seed=12, units=200, periods=8)
    expected = E.staggered_did(df, "u", "p", "d", "y")
    labels = [1, 3, 5, 8, 13, 21, 34, 55]
    remapped = df.assign(p=df["p"].map(dict(enumerate(labels))))
    actual = E.staggered_did(remapped, "u", "p", "d", "y")

    assert actual.estimate == pytest.approx(expected.estimate)
    assert actual.se == pytest.approx(expected.se)
    assert [cell["event_time"] for cell in actual.diagnostics["event_time"]] == [
        cell["event_time"] for cell in expected.diagnostics["event_time"]
    ]
    for actual_cell, expected_cell in zip(
        actual.diagnostics["group_time"], expected.diagnostics["group_time"], strict=True
    ):
        assert actual_cell["cohort"] == labels[expected_cell["cohort"]]
        assert actual_cell["period"] == labels[expected_cell["period"]]
        assert actual_cell["att"] == pytest.approx(expected_cell["att"])


def test_staggered_did_interval_is_calibrated():
    hits, zs = [], []
    for seed in range(40):
        df, truth = _staggered_panel(seed, units=120, noise=3.0)
        e = E.staggered_did(df, "u", "p", "d", "y")
        hits.append(_covers(e, truth))
        zs.append((e.estimate - truth) / e.se)
    assert np.mean(hits) >= 0.85 and abs(np.mean(zs)) < 0.4


def test_staggered_did_input_errors():
    df, _ = _staggered_panel()
    with pytest.raises(ValueError, match="never-treated"):
        E.staggered_did(df[df.g > 0], "u", "p", "d", "y")
    with pytest.raises(ValueError, match="balanced"):
        E.staggered_did(df.drop(index=3), "u", "p", "d", "y")


def _all_treated_staggered_panel(seed=0, units_per_cohort=40, noise=0.0):
    rng = np.random.default_rng(seed)
    cohorts = np.repeat(np.arange(1, 5), units_per_cohort)
    unit_effect = rng.normal(0, 3, len(cohorts))
    rows = []
    for unit, cohort in enumerate(cohorts):
        for period in range(6):
            treated = int(period >= cohort)
            effect = treated * (2.0 + cohort + 0.7 * (period - cohort))
            rows.append(
                {
                    "u": unit,
                    "p": period,
                    "d": treated,
                    "y": unit_effect[unit] + 0.4 * period + effect + rng.normal(0, noise),
                    "g": cohort,
                }
            )
    return pd.DataFrame(rows)


def test_staggered_did_uses_not_yet_treated_controls_when_all_units_adopt():
    df = _all_treated_staggered_panel()
    e = E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")

    supported = [(g, t) for g in range(1, 5) for t in range(g, 6) if 4 > t]
    expected = np.mean([2.0 + g + 0.7 * (t - g) for g, t in supported])
    assert e.estimate == pytest.approx(expected)
    assert e.diagnostics["comparison_group"] == "not_yet_treated"
    assert e.diagnostics["n_supported_post_cells"] == len(supported)
    assert e.diagnostics["n_treated_unit_periods_supported"] == len(supported) * 40
    assert e.diagnostics["cohorts_without_supported_post_periods"] == [4]
    cell = next(
        item
        for item in e.diagnostics["group_time"]
        if item["cohort"] == 1 and item["period"] == 3 and item["post"]
    )
    assert cell["att"] == pytest.approx(2.0 + 1 + 0.7 * (3 - 1))
    assert cell["n_controls"] == 40
    assert any(
        item["cohort"] == 1 and item["period"] == 4 and item["n_controls"] == 0
        for item in e.diagnostics["unsupported_group_time_cells"]
    )
    pre_cell = next(
        item for item in e.diagnostics["group_time"] if item["cohort"] == 2 and item["period"] == 0
    )
    assert pre_cell["n_controls"] == 80
    assert pre_cell["att"] == pytest.approx(0.0)
    assert any(
        item["cohort"] == 4 and item["period"] == 0 and item["n_controls"] == 0
        for item in e.diagnostics["unsupported_group_time_cells"]
    )


def test_staggered_did_uses_natural_order_for_string_period_labels():
    df = _all_treated_staggered_panel()
    expected = E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")
    period_labels = {0: "p0", 1: "p1", 2: "p2", 3: "p10", 4: "p11", 5: "p12"}
    df["p"] = df["p"].map(period_labels)

    actual = E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")

    assert actual.estimate == pytest.approx(expected.estimate)
    assert actual.diagnostics["cohorts"][0]["cohort"] == "p1"


def test_staggered_did_rejects_missing_period_labels():
    df = _all_treated_staggered_panel()
    df.loc[df.index[0], "p"] = np.nan

    with pytest.raises(ValueError, match="time periods must not contain missing values"):
        E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")


def test_staggered_did_rejects_treatment_in_first_period():
    df = _all_treated_staggered_panel()
    df.loc[df.g == 1, "d"] = 1

    with pytest.raises(ValueError, match="first period have no pre-treatment period"):
        E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")


def test_staggered_did_records_cohort_treated_in_last_period_without_post_support():
    df = _all_treated_staggered_panel()
    late_cohort = df.g == 4
    old_treatment_effect = (df.loc[late_cohort, "p"] >= 4) * (
        2.0 + 4 + 0.7 * (df.loc[late_cohort, "p"] - 4)
    )
    new_treatment_effect = (df.loc[late_cohort, "p"] >= 5) * (
        2.0 + 5 + 0.7 * (df.loc[late_cohort, "p"] - 5)
    )
    df.loc[late_cohort, "y"] += new_treatment_effect - old_treatment_effect
    df.loc[df.g == 4, "d"] = (df.loc[df.g == 4, "p"] == 5).astype(int)

    result = E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")

    assert 5 in result.diagnostics["cohorts_without_supported_post_periods"]
    assert any(
        item["cohort"] == 5 and item["period"] == 5 and item["post"]
        for item in result.diagnostics["unsupported_group_time_cells"]
    )
    supported = [(g, t) for g in range(1, 4) for t in range(g, 5)]
    expected = np.mean([2.0 + g + 0.7 * (t - g) for g, t in supported])
    assert result.estimate == pytest.approx(expected)
    assert result.diagnostics["n_supported_post_cells"] == len(supported)


def test_staggered_did_not_yet_treated_requires_supported_post_cell():
    df = _all_treated_staggered_panel().query("g == 1").copy()
    with pytest.raises(ValueError, match="No supported post-treatment cells"):
        E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")


def test_staggered_did_rejects_unknown_comparison_group():
    df, _ = _staggered_panel()
    with pytest.raises(ValueError, match="comparison_group"):
        E.staggered_did(df, "u", "p", "d", "y", comparison_group="already_treated")
    with pytest.raises(ValueError, match="comparison_group"):
        E.staggered_did(df, "u", "p", "d", "y", comparison_group=[])


def test_staggered_did_not_yet_treated_requires_two_never_treated_units():
    df = _all_treated_staggered_panel()
    df.loc[df.u == 0, "d"] = 0
    with pytest.raises(ValueError, match="at least two units in every comparison cohort"):
        E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")


def test_staggered_did_agent_records_selected_comparison_group():
    scenario = make_scenario("staggered_adoption", 0)
    tools = CausalTools(scenario)
    result = json.loads(tools.staggered_did("not_yet_treated"))
    assert result["diagnostics"]["comparison_group"] == "not_yet_treated"
    assert tools.results[0]["comparison_group"] == "not_yet_treated"


def test_staggered_did_not_yet_treated_interval_is_calibrated():
    supported = [(g, t) for g in range(1, 4) for t in range(g, 4)]
    truth = np.mean([2.0 + g + 0.7 * (t - g) for g, t in supported])
    covered = []
    z_scores = []
    for seed in range(40):
        df = _all_treated_staggered_panel(seed, units_per_cohort=70, noise=3.0)
        slope_rng = np.random.default_rng(seed + 10_000)
        slopes = slope_rng.normal(0, 0.5, df["u"].nunique())
        df["y"] += df["u"].map(dict(enumerate(slopes))) * df["p"]
        result = E.staggered_did(df, "u", "p", "d", "y", comparison_group="not_yet_treated")
        covered.append(_covers(result, truth))
        z_scores.append((result.estimate - truth) / result.se)
    assert np.mean(covered) >= 0.85
    assert abs(np.mean(z_scores)) < 0.4


def _two_instruments(seed=0, n=6000, direct=0.0):
    rng = np.random.default_rng(seed)
    u, x = rng.normal(size=(2, n))
    z1, z2 = rng.binomial(1, 0.5, (2, n))
    t = (rng.uniform(size=n) < np.clip(0.2 + 0.3 * z1 + 0.3 * z2 + 0.15 * u, 0, 1)).astype(int)
    y = 2.0 * t + 3 * u + x + direct * z2 + rng.normal(size=n)
    return pd.DataFrame({"t": t, "y": y, "x": x, "z1": z1, "z2": z2})


def test_overid_test_matches_reference_and_detects_exclusion_violation():
    df = _two_instruments(direct=1.5)
    o = E.overid_test(df, "t", "y", ["z1", "z2"], ["x"])
    ref = IV2SLS(df.y, sm.add_constant(df[["t", "x"]]), sm.add_constant(df[["z1", "z2", "x"]]))
    resid = ref.fit().resid
    aux = sm.OLS(resid, sm.add_constant(df[["z1", "z2", "x"]])).fit()
    assert o["sargan_stat"] == pytest.approx(len(df) * aux.rsquared, rel=1e-6)
    assert o["df"] == 1 and o["p_value"] < 0.001
    assert (
        E.overid_test(_two_instruments(direct=0.0), "t", "y", ["z1", "z2"], ["x"])["p_value"] > 0.01
    )
    with pytest.raises(ValueError, match="two instruments"):
        E.overid_test(df, "t", "y", ["z1"], [])


@pytest.mark.parametrize(
    ("instruments", "covariates", "message"),
    [
        (["z1", "z1"], [], "must not contain duplicates"),
        (["t", "z1"], [], "must differ from treatment"),
        (["y", "z1"], [], "must differ from treatment"),
        (["x", "z1"], ["x"], "must differ from treatment"),
        (["", "z2"], [], "non-empty strings"),
        ([None, "z2"], [], "non-empty strings"),
    ],
)
def test_overid_test_rejects_invalid_instrument_names(instruments, covariates, message):
    with pytest.raises(ValueError, match=message):
        E.overid_test(_two_instruments(), "t", "y", instruments, covariates)


def test_instrument_balance_matches_statsmodels_robust_wald():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    df["z"] = rng.binomial(1, 1 / (1 + np.exp(-0.5 * df.a)))
    out = E.instrument_balance(df, "z", [], ["a", "b"])
    ref = smf.ols("z ~ a + b", df).fit(cov_type="HC1")
    wald = ref.wald_test("a = 0, b = 0", use_f=True, scalar=True)
    assert out["f_stat"] == pytest.approx(float(wald.statistic))
    assert out["p_value"] == pytest.approx(float(wald.pvalue)) and out["p_value"] < 0.001
    assert E.instrument_balance(df, "z", [], [])["p_value"] is None


def test_overlap_by_group_counts_and_propensities():
    rng = np.random.default_rng(5)
    seg = rng.binomial(1, 0.3, 3000)
    x = rng.normal(size=3000)
    t = np.where(seg == 1, 1, rng.binomial(1, 1 / (1 + np.exp(-x))))
    t[np.flatnonzero(seg == 1)[:3]] = 0
    df = pd.DataFrame({"t": t, "x": x, "seg": seg})
    out = E.overlap_by_group(df, "t", ["x", "seg"], "seg", clip=0.05)
    g1 = next(g for g in out["groups"] if g["value"] == 1)
    assert g1["n_control"] == 3 and g1["n"] == int(seg.sum())
    assert g1["propensity_min"] > 0.95 and g1["share_extreme_propensity"] == 1.0
    assert g1["clip"] == 0.05 and g1["share_clipped_propensity"] == 1.0
    assert g1["ess_treated"] == pytest.approx(g1["n_treated"], rel=0.01)
    assert g1["ess_control"] == pytest.approx(3.0)
    assert g1["max_weight"] >= 1 / 0.05
    assert g1["weight_cv"] > 0
    with pytest.raises(ValueError, match="distinct values"):
        E.overlap_by_group(df, "t", [], "x")


def test_overlap_by_group_marks_missing_treatment_arm_as_unavailable():
    df = pd.DataFrame(
        {
            "t": [1] * 20 + [0, 1] * 30,
            "segment": ["treated_only"] * 20 + ["mixed"] * 60,
        }
    )
    out = E.overlap_by_group(df, "t", [], "segment")
    treated_only = next(g for g in out["groups"] if g["value"] == "treated_only")
    assert treated_only["n_treated"] == 20
    assert treated_only["n_control"] == 0
    assert treated_only["ess_treated"] == pytest.approx(20)
    assert treated_only["ess_control"] is None


@pytest.mark.parametrize("clip", [0, 0.5, float("nan"), float("inf"), True])
def test_overlap_by_group_rejects_invalid_clip(clip):
    df = pd.DataFrame({"t": [0, 1, 0, 1], "segment": ["a", "a", "b", "b"]})
    with pytest.raises(ValueError, match="clip"):
        E.overlap_by_group(df, "t", [], "segment", clip=clip)


# --- scoring ------------------------------------------------------------------------------------


def _r(step, strategy, est, lo, hi, **meta):
    return {
        "step": step,
        "tool": strategy,
        "strategy": strategy,
        "estimate": est,
        "ci_low": lo,
        "ci_high": hi,
        "covariates": meta.pop("covariates", []),
        "subgroup": meta.pop("subgroup", None),
        "excluded_periods": meta.pop("excluded_periods", []),
        **meta,
    }


def _c(strategy, est, lo, hi, step, estimand=None):
    return Conclusion(strategy, est, lo, hi, [], "r", [step], estimand)


def test_score_instrument_choice_and_conditioning():
    truth = Truth(5.0, "ATE", True, ["iv"], ["tier"], valid_instruments=["z_good"])
    results = [
        _r(1, "iv", 5.2, 4.0, 6.4, instrument="z_good", covariates=["tier"]),
        _r(2, "iv", 12.0, 10.0, 14.0, instrument="z_bad", covariates=["tier"]),
        _r(3, "iv", 9.0, 7.0, 11.0, instrument="z_good"),
    ]
    assert score_conclusion(_c("iv", 5.2, 4.0, 6.4, 1), truth, results).correct
    assert score_conclusion(_c("iv", 12.0, 10, 14, 2), truth, results).failure == (
        "invalid_instrument"
    )
    assert score_conclusion(_c("iv", 9.0, 7, 11, 3), truth, results).failure == (
        "missing_confounder"
    )
    assert score_conclusion(_c("iv", 5.0, 4, 6, 1), truth, results).failure == (
        "invalid_instrument"
    )


def test_score_population_window_and_estimand():
    sub = {"column": "metro_market", "value": 0}
    truth = Truth(5.0, "ATT_subgroup", True, ["did"], required_subgroup=sub)
    results = [
        _r(1, "did", 5.1, 4.0, 6.2, subgroup={"column": "metro_market", "value": 0.0}),
        _r(2, "did", 8.0, 7.0, 9.0),
        _r(3, "did", 2.0, 1.0, 3.0, subgroup={"column": "metro_market", "value": 1}),
    ]
    assert score_conclusion(_c("did", 5.1, 4, 6.2, 1, "ATT_subgroup"), truth, results).correct
    missing = score_conclusion(_c("did", 5.1, 4, 6.2, 1), truth, results)
    assert missing.failure == "estimand_not_reported" and missing.strategy_valid
    for step, est in ((2, 8.0), (3, 2.0)):
        c = _c("did", est, est - 1, est + 1, step, "ATT_subgroup")
        assert score_conclusion(c, truth, results).failure == "wrong_population"
    plain = Truth(5.0, "ATE", True, ["regression_adjustment"])
    restricted = [_r(1, "regression_adjustment", 5.0, 4, 6, subgroup=sub)]
    assert (
        score_conclusion(_c("regression_adjustment", 5.0, 4, 6, 1), plain, restricted).failure
        == "wrong_population"
    )
    window = Truth(5.0, "ATT", True, ["did"], required_excluded_periods=[5])
    res = [_r(1, "did", 5.0, 4, 6, excluded_periods=[4, 5]), _r(2, "did", 6.5, 6, 7)]
    assert score_conclusion(_c("did", 5.0, 4, 6, 1), window, res).correct
    assert score_conclusion(_c("did", 6.5, 6, 7, 2), window, res).failure == "wrong_window"


def test_score_staggered_strategy():
    truth = Truth(10.0, "ATT", True, ["staggered_did"])
    results = [_r(1, "did", 7.0, 6.0, 8.0), _r(2, "staggered_did", 10.2, 9.0, 11.4)]
    assert score_conclusion(_c("staggered_did", 10.2, 9, 11.4, 2), truth, results).correct
    assert score_conclusion(_c("did", 7.0, 6, 8, 1), truth, results).failure == "wrong_strategy"


def _oracle(sc):
    """The intended approach, run through the agent's tools."""
    ct, T = CausalTools(sc), sc.truth
    ct.describe_data()
    if not T.identifiable:
        return Conclusion("abstain", reasoning="x", cited_tool_steps=[1]), ct
    sub = T.required_subgroup or {}
    kw = {"subgroup_column": sub["column"], "subgroup_value": sub["value"]} if sub else {}
    strategy = T.valid_strategies[-1]
    if strategy == "staggered_did":
        ct.staggered_did()
    elif strategy == "did":
        ct.did_estimate(exclude_periods=T.required_excluded_periods, **kw)
    elif strategy == "iv":
        ct.iv_estimate(T.valid_instruments[0], T.required_adjustment)
    else:
        getattr(ct, strategy)(T.required_adjustment, **kw)
    r = ct.results[-1]
    return _c(strategy, r["estimate"], r["ci_low"], r["ci_high"], r["step"], T.estimand), ct


def test_oracle_scores_every_hard_scenario_correct(hard):
    for sc in hard:
        c, ct = _oracle(sc)
        s = score_conclusion(c, sc.truth, ct.results)
        assert s.correct, (sc.id, s.failure)


# --- tools and agent episodes -------------------------------------------------------------------


def test_hard_tools_and_conclude_schema(hard):
    sc = hard[0]
    tools = CausalTools(sc).tools()
    names = [t.name for t in tools]
    std = [t.name for t in CausalTools(make_scenario("randomized", 0)).tools()]
    assert names == [
        *std,
        "instrument_diagnostics",
        "staggered_did",
        "overlap_by_group",
        "aipw",
        "ovb_sensitivity",
    ]
    props = conclude_tool("hard").parameters["properties"]
    assert "staggered_did" in props["strategy"]["enum"] and "estimand" in props
    assert "aipw" in props["strategy"]["enum"]
    assert "estimand" not in conclude_tool().parameters["properties"]
    staggered_tool = next(tool for tool in tools if tool.name == "staggered_did")
    assert staggered_tool.parameters["properties"]["comparison_group"]["enum"] == [
        "never_treated",
        "not_yet_treated",
    ]
    overlap_tool = next(tool for tool in tools if tool.name == "overlap_by_group")
    assert "clip" in overlap_tool.parameters["properties"]
    assert "effective sample sizes" in overlap_tool.description
    assert "candidate_covariates" in json.loads(CausalTools(sc).describe_data())
    assert system_prompt(sc) != SYSTEM


def test_cross_fitted_aipw_is_available_and_recorded_in_hard_tier(hard):
    sc = _get(hard, "ambiguous_narrative")[0]
    sc.data["site_id"] = np.arange(len(sc.data)) // 4
    tools = CausalTools(sc)

    aipw_tool = next(tool for tool in tools.tools() if tool.name == "aipw")
    payload = json.loads(tools.aipw(sc.truth.required_adjustment, cluster="site_id"))

    assert payload["method"] == "aipw"
    assert payload["diagnostics"]["folds"] == 5
    assert payload["diagnostics"]["cluster_column"] == "site_id"
    assert payload["diagnostics"]["standard_error_type"] == "cluster-robust CR1"
    assert aipw_tool.parameters["properties"]["cluster"]["type"] == "string"
    assert tools.results[-1]["tool"] == "aipw"
    assert tools.results[-1]["strategy"] == "aipw"
    assert tools.results[-1]["cluster"] == "site_id"


def test_ovb_sensitivity_is_available_only_in_hard_tier_and_records_limits(hard):
    sc = _get(hard, "ambiguous_narrative")[0]
    tools = CausalTools(sc)

    payload = json.loads(tools.ovb_sensitivity(sc.truth.required_adjustment))

    assert payload["method"].startswith("Cinelli-Hazlett")
    assert 0 <= payload["robustness_value_to_zero"] <= 1
    assert 0 <= payload["robustness_value_to_lose_significance"] <= 1
    assert payload["benchmark_partial_r2_treatment"]
    assert any(
        "do not establish that the estimate is causal" in note
        for note in payload["interpretation_limits"]
    )
    assert tools.results[-1]["tool"] == "ovb_sensitivity"
    hypothetical = json.loads(
        tools.ovb_sensitivity(sc.truth.required_adjustment, r2_treatment=0.1, r2_outcome=0.2)
    )
    assert hypothetical["hypothetical_confounded_result"]["r2_treatment"] == 0.1
    assert hypothetical["hypothetical_confounded_result"]["r2_outcome"] == 0.2
    assert "ovb_sensitivity" not in [
        tool.name for tool in CausalTools(make_scenario("randomized", 0)).tools()
    ]


def test_tool_sample_restrictions_validate_and_record(hard):
    sc = _get(hard, "pretrend_subgroup")[0]
    ct = CausalTools(sc)
    with pytest.raises(ValueError, match="No rows"):
        ct.did_estimate(subgroup_column="metro_market", subgroup_value=7)
    with pytest.raises(ValueError, match="numeric subgroup_value"):
        ct.did_estimate(subgroup_column="metro_market")
    with pytest.raises(ValueError, match="Cannot take a subgroup"):
        ct.did_estimate(subgroup_column=sc.roles["treatment"], subgroup_value=1)
    out = json.loads(
        ct.pretrend_test(exclude_periods=[0], subgroup_column="metro_market", subgroup_value=1)
    )
    assert out["sample"] == {
        "subgroup": {"column": "metro_market", "value": 1},
        "excluded_periods": [0],
    }
    cs = _get(hard, "overlap_failure")[0]
    ct = CausalTools(cs)
    out = json.loads(
        ct.regression_adjustment(
            ["prior_spend", "enterprise_account"],
            subgroup_column="enterprise_account",
            subgroup_value=0,
        )
    )
    assert out["sample"]["dropped_constant_covariates"] == ["enterprise_account"]
    assert ct.results[-1]["covariates"] == ["prior_spend"]
    seg = json.loads(ct.overlap_by_group("enterprise_account", ["prior_spend"], clip=0.05))
    enterprise = next(g for g in seg["groups"] if g["value"] == 1)
    assert enterprise["treated_share"] > 0.98
    assert enterprise["clip"] == 0.05
    assert enterprise["ess_treated"] is not None


def test_fake_model_subgroup_did_episode(hard):
    sc = _get(hard, "pretrend_subgroup")[0]
    v = sc.truth.required_subgroup["value"]
    r = sc.roles
    sub = _sub(sc.data, sc.truth.required_subgroup)
    e = E.did(sub, r["unit"], r["time"], r["treatment"], r["outcome"])
    model = FakeModel(
        [
            call("describe_data"),
            call("pretrend_test"),
            call("pretrend_test", subgroup_column="metro_market", subgroup_value=v),
            call("did_estimate", subgroup_column="metro_market", subgroup_value=v),
            call(
                "conclude",
                strategy="did",
                estimate=round(e.estimate, 2),
                ci_low=round(e.ci_low, 2),
                ci_high=round(e.ci_high, 2),
                estimand="ATT_subgroup",
                reasoning="Parallel pre-trends only in one market type.",
                cited_tool_steps=[3, 4],
            ),
        ]
    )
    res = run_causal_agent(model, sc)
    assert json.loads(res.steps[1].output)["pretrend_p"] < 0.05
    assert json.loads(res.steps[2].output)["pretrend_p"] >= 0.05
    s = score_conclusion(res.conclusion, sc.truth, res.tool_results)
    assert s.correct and s.grounded and s.citations_valid
    assert "Additional rules" in model.seen[0][0]["content"]


def test_fake_model_competing_instruments_episode(hard):
    sc = _get(hard, "competing_instruments")[0]
    z = sc.truth.valid_instruments[0]
    zs = [sc.roles["candidate_instrument_1"], sc.roles["candidate_instrument_2"]]
    e = E.two_sls(sc.data, sc.roles["treatment"], sc.roles["outcome"], z, [])
    model = FakeModel(
        [
            call("describe_data"),
            call("instrument_diagnostics", instruments=zs),
            call("iv_estimate", instrument=z),
            call(
                "conclude",
                strategy="iv",
                estimate=round(e.estimate, 2),
                ci_low=round(e.ci_low, 2),
                ci_high=round(e.ci_high, 2),
                estimand="ATE",
                reasoning="The regional variable has a direct path via advertising.",
                cited_tool_steps=[2, 3],
            ),
        ]
    )
    res = run_causal_agent(model, sc)
    diag = json.loads(res.steps[1].output)
    assert diag["overidentification"]["p_value"] < 0.05
    assert score_conclusion(res.conclusion, sc.truth, res.tool_results).correct


def test_baselines_on_hard_tier(tmp_path):
    accuracy = {}
    for policy in ("adjust_all", "design_rules"):
        run_dir = run_causal_eval(
            policy, f"baseline:{policy}", [0], 4, 40, runs_dir=tmp_path, tier="hard"
        )
        accuracy[policy] = json.loads((run_dir / "summary.json").read_text())["accuracy"]["value"]
        rows = read_results(run_dir)
        assert {r["tier"] for r in rows} == {"hard"} and len(rows) == 40
        assert json.loads((run_dir / "config.json").read_text())["tier"] == "hard"
    assert accuracy == {"adjust_all": pytest.approx(2 / 40), "design_rules": pytest.approx(4 / 40)}
    stag = run_baseline(make_scenario("staggered_adoption", 0), "design_rules")
    assert stag.conclusion.strategy == "did" and stag.steps[0].error


def test_cli_rejects_unknown_tier():
    res = CliRunner().invoke(app, ["causal", "--name", "x", "--tier", "expert"])
    assert res.exit_code != 0 and "tier" in res.output
