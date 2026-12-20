import numpy as np

from dsal.rca import tools as T
from dsal.rca.agent import baseline_report
from dsal.rca.baselines import _holm_significant_slices, multi_cause_report, standout_slices
from dsal.rca.evaluate import score_report
from dsal.rca.scenarios import _plant, build_scenarios

SCENARIOS = build_scenarios(40, 7)  # a seed not used while choosing thresholds


def _by_family(family):
    return [sc for sc in SCENARIOS if sc.family == family]


def test_finds_both_causes_where_the_single_baseline_finds_one():
    for sc in _by_family("two_causes"):
        assert score_report(multi_cause_report(sc), sc.truth)["exact_match"], sc.id
        assert not score_report(baseline_report(sc), sc.truth)["exact_match"], sc.id


def test_does_not_add_spurious_causes_to_single_slice_changes():
    for sc in _by_family("single_slice_drop"):
        assert len(standout_slices(sc, sc.metric)) == 1, sc.id
        assert score_report(multi_cause_report(sc), sc.truth)["exact_match"], sc.id


def test_rate_metrics_and_noise_keep_the_single_baseline_behaviour():
    for sc in _by_family("mix_shift") + _by_family("noise_only"):
        assert multi_cause_report(sc) == baseline_report(sc), sc.id


def test_holm_correction_suppresses_a_seeded_null_slice_finding():
    # This raw null scenario is significant overall and has one standout slice before correction.
    sc = _plant(np.random.default_rng([818, 0, 52]), "noise_only", 52, 818)
    assert T.significance(sc, sc.metric)["p_value"] < 0.05
    assert _holm_significant_slices(sc, sc.metric) == set()
    assert standout_slices(sc, sc.metric) == []
