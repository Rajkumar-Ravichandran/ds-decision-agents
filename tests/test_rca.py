import json

import numpy as np
import pytest

from dsal.agent_loop import ToolStep
from dsal.llm import FakeModel, Reply, ToolCall
from dsal.rca import tools as T
from dsal.rca.agent import (
    baseline_report,
    check_claim,
    critique,
    evidence_map,
    investigate,
    question,
)
from dsal.rca.evaluate import read_results, run_rca_eval, score_report, summarize
from dsal.rca.scenarios import ALPHA, DIMENSIONS, FAMILIES, RootCause, Truth, make_scenario
from dsal.testing import call


@pytest.fixture(scope="module")
def by_family():
    return {
        f: [make_scenario(i, seed=s, family=f) for i, s in [(0, 0), (1, 1), (2, 2)]]
        for f in FAMILIES
    }


def test_scenarios_are_deterministic_and_round_robin():
    a, b = make_scenario(3, seed=5), make_scenario(3, seed=5)
    assert a.id == b.id and a.family == FAMILIES[3]
    assert a.frame.equals(b.frame)
    assert not a.frame.equals(make_scenario(3, seed=6).frame)


def test_question_does_not_reveal_precomputed_change(monkeypatch):
    sc = make_scenario(0, seed=5, family="single_slice_drop")

    def reject_precomputed_significance(*_args, **_kwargs):
        raise AssertionError("the question must not inspect the precomputed change")

    monkeypatch.setattr(T, "significance", reject_precomputed_significance)
    prompt = question(sc)

    assert f"How did {sc.metric} change" in prompt
    assert "Use tools to quantify the change." in prompt
    assert "went up" not in prompt and "went down" not in prompt


def test_significance_agrees_with_truth(by_family):
    for family, scs in by_family.items():
        for sc in scs:
            p = T.significance(sc, sc.metric)["p_value"]
            assert (p < ALPHA) == (family != "noise_only"), (sc.id, p)


def test_mix_shift_has_no_within_segment_rate_change(by_family):
    for sc in by_family["mix_shift"]:
        d = T.decompose(sc, "conversion_rate", "segment")
        assert abs(d["rate_effect"]) < 0.2 * abs(d["mix_effect"])
        for row in d["rows"]:
            assert abs(row["rate_change"]) / row["rate_baseline"] < 0.06
        cause = sc.truth.root_causes[0]
        grown = next(r for r in d["rows"] if r["value"] == cause.value)
        assert grown["share_change"] > 0.05


def test_rate_change_keeps_mix_stable(by_family):
    for sc in by_family["rate_change"]:
        cause = sc.truth.root_causes[0]
        d = T.decompose(sc, "conversion_rate", cause.dimension)
        assert abs(d["mix_effect"]) < 0.2 * abs(d["rate_effect"])
        row = next(r for r in d["rows"] if r["value"] == cause.value)
        assert (row["rate_change"] > 0) == (cause.direction == "up")


def test_shift_share_identity_exact():
    rng = np.random.default_rng(0)
    for _ in range(20):
        den0, den1 = rng.integers(1, 1000, 5), rng.integers(1, 1000, 5)
        num0, num1 = rng.binomial(den0, 0.1), rng.binomial(den1, 0.2)
        ss = T.shift_share(num0, den0, num1, den1)
        parts = ss["rate"].sum() + ss["mix"].sum() + ss["interaction"].sum()
        assert parts == pytest.approx(ss["total"], abs=1e-12)


@pytest.mark.parametrize(
    ("num0", "den0", "num1", "den1", "message"),
    [
        ([0], [0], [0], [1], "baseline denominator total"),
        ([0], [1], [0], [0], "current denominator total"),
        ([0], [1, 2], [0], [1, 2], "same non-zero length"),
        ([0], [1], [0, 1], [1], "same non-zero length"),
        ([np.nan], [1], [0], [1], "finite values"),
        ([0], [-1], [0], [1], "non-negative"),
        ([0, 0], [1e308, 1e308], [0, 0], [1, 1], "baseline denominator total"),
        ([], [], [], [], "same non-zero length"),
        ([[0]], [[1]], [[0]], [[1]], "one-dimensional"),
    ],
)
def test_shift_share_rejects_undefined_or_malformed_inputs(num0, den0, num1, den1, message):
    with pytest.raises(ValueError, match=message):
        T.shift_share(num0, den0, num1, den1)


def test_tool_decomposition_and_contributions_sum_to_total(by_family):
    sc = by_family["mix_shift"][0]
    for dim in DIMENSIONS:
        d = T.decompose(sc, "conversion_rate", dim)
        assert d["rate_effect"] + d["mix_effect"] + d["interaction"] == pytest.approx(
            d["total_change"], rel=1e-4
        )
        c = T.contributions(sc, "aov", dim)
        assert sum(r["contribution"] for r in c["rows"]) == pytest.approx(
            c["total_change"], rel=1e-4
        )
    c = T.contributions(sc, "revenue", "region")
    assert sum(r["delta"] for r in c["rows"]) == pytest.approx(c["total_change"], rel=1e-4)
    with pytest.raises(ValueError, match="rate metric"):
        T.decompose(sc, "revenue", "region")


def test_single_slice_is_top_contributor(by_family):
    for sc in by_family["single_slice_drop"]:
        cause = sc.truth.root_causes[0]
        top = T.contributions(sc, sc.metric, cause.dimension)["rows"][0]
        assert top["value"] == cause.value and top["delta"] < 0


def test_completeness_flags_only_missing_loads(by_family):
    for sc in by_family["data_quality"]:
        cause = sc.truth.root_causes[0]
        top = T.data_completeness(sc)["incomplete_slices"][0]
        assert (top["dimension"], top["value"]) == (cause.dimension, cause.value)
        assert top["missing_share_on_those_days"] == 1.0
    assert T.data_completeness(by_family["noise_only"][0])["incomplete_slices"] == []


def test_known_events_window(by_family):
    sc = by_family["expected_seasonality"][0]
    events = T.known_events(sc, *sc.current)["events"]
    assert events and events[0]["category"] in ("promotion", "public_holiday")
    assert events[0]["expected_metrics"] == ["sessions", "orders", "revenue"]
    assert events[0]["expected_direction"] in ("up", "down")
    other = by_family["single_slice_drop"][0]
    assert T.known_events(other, *other.current)["events"] == []
    assert [event["category"] for event in T.known_events(other)["events"]] == [
        "internal_change",
        "planned_promotion",
    ]


def test_tools_reject_bad_arguments(by_family):
    sc = by_family["noise_only"][0]
    with pytest.raises(ValueError, match="Unknown dimension"):
        T.contributions(sc, "revenue", "country")
    with pytest.raises(ValueError, match="Unknown region"):
        T.significance(sc, "revenue", "region", "Mars")
    with pytest.raises(ValueError, match="different dimension"):
        T.drilldown(sc, "revenue", "region", "West", "region")


def _truth_two():
    return Truth(
        [
            RootCause("region", "West", "down", "volume", "revenue"),
            RootCause(
                "segment",
                "consumer",
                "up",
                "mix",
                "revenue",
                [("segment", "small_business", "down")],
            ),
        ],
        is_real_change=True,
    )


def _report(causes, real=True, expected=False, data=False):
    return {
        "is_real_change": real,
        "is_expected": expected,
        "data_issue": data,
        "root_causes": [
            {"dimension": d, "value": v, "direction": dr, "mechanism": m, "evidence_step": 0}
            for d, v, dr, m in causes
        ],
        "narrative": "",
    }


def test_score_report_matching_and_flags():
    truth = _truth_two()
    s = score_report(
        _report(
            [("region", "west", "down", "volume"), ("segment", "small_business", "down", "rate")]
        ),
        truth,
    )
    assert (s["tp"], s["fp"], s["fn"]) == (2, 0, 0) and s["exact_match"]
    assert s["mechanism_correct"] == 1 and s["false_incident"] is None
    s = score_report(
        _report([("region", "West", "up", "volume"), ("channel", "app", "down", "volume")]), truth
    )
    assert (s["tp"], s["fp"], s["fn"]) == (0, 2, 2) and not s["exact_match"]

    noise = Truth([], is_real_change=False)
    assert score_report(_report([]), noise)["false_incident"] is True
    quiet = score_report(_report([], real=False), noise)
    assert quiet["exact_match"] and quiet["false_incident"] is False

    seasonal = Truth([], is_real_change=True, is_expected=True)
    assert score_report(_report([], expected=True), seasonal)["exact_match"]
    assert (
        score_report(_report([("region", "West", "up", "volume")], expected=True), seasonal)["fp"]
        == 1
    )

    failed = score_report(None, noise)
    assert failed["failed"] and not failed["exact_match"] and failed["fn"] == 0


def test_summarize_micro_precision_recall_and_rates():
    truth = _truth_two()
    noise = Truth([], is_real_change=False)

    def row(item, family, report, t, seed=0):
        return {
            "item_id": item,
            "family": family,
            "seed": seed,
            "score": score_report(report, t),
            "score_raw": score_report(report, t),
            "dropped": [],
            "stopped_reason": "final",
            "repairs": [],
            "n_steps": 4,
            "latency_s": 1.0,
            "prompt_tokens": 10,
            "completion_tokens": 5,
        }

    rows = [
        row("a", "two_causes", _report([("region", "West", "down", "volume")]), truth),
        row(
            "b",
            "two_causes",
            _report([("region", "West", "down", "volume"), ("channel", "app", "up", "volume")]),
            truth,
        ),
        row("c", "noise_only", _report([]), noise),
        row("c", "noise_only", _report([], real=False), noise, seed=1),
    ]
    s = summarize(rows)
    assert s["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["recall"] == pytest.approx(2 / 4)
    assert s["false_incident_rate"]["rate"] == 0.5
    assert s["by_family"]["noise_only"]["exact_match"] == 0.5
    assert s["n_items"] == 3 and s["tokens_per_run"] == 15
    assert s["critic"]["claims_dropped"] == 0


def _step(output: dict, error=False):
    return ToolStep("x", {}, json.dumps(output), error)


def test_critic_checks_cited_evidence():
    steps = [
        _step(
            {
                "evidence_id": 0,
                "rows": [
                    {"dimension": "region", "value": "West", "delta": -50.0, "pct_change": -20.0}
                ],
            }
        ),
        _step(
            {
                "evidence_id": 1,
                "rows": [
                    {
                        "dimension": "segment",
                        "value": "consumer",
                        "share_change": 0.1,
                        "rate_change": -0.0001,
                    }
                ],
            }
        ),
        _step(
            {
                "evidence_id": 2,
                "incomplete_slices": [
                    {"dimension": "channel", "value": "app", "missing_days": ["2026-01-01"]}
                ],
            }
        ),
        _step({"evidence_id": 3, "slice": {"region": "East"}, "total_change": 12.0, "rows": []}),
        ToolStep("x", {}, "Error: boom", True),
    ]
    ev = evidence_map(steps)
    assert sorted(ev) == [0, 1, 2, 3]

    def claim(d, v, dr, m, step):
        return {"dimension": d, "value": v, "direction": dr, "mechanism": m, "evidence_step": step}

    assert check_claim(claim("region", "west", "down", "volume", 0), ev) is None
    assert check_claim(claim("region", "West", "up", "volume", 0), ev) == "direction_not_supported"
    assert check_claim(claim("region", "South", "down", "volume", 0), ev) == "slice_not_in_evidence"
    assert check_claim(claim("region", "West", "down", "volume", 9), ev) == "evidence_not_found"
    assert check_claim(claim("region", "West", "down", "volume", None), ev) == "no_evidence_step"
    assert check_claim(claim("region", "Mars", "down", "volume", 0), ev) == "invalid_claim"
    assert check_claim(claim("segment", "consumer", "up", "mix", 1), ev) is None
    assert (
        check_claim(claim("segment", "consumer", "down", "mix", 1), ev) == "direction_not_supported"
    )
    assert check_claim(claim("channel", "app", "down", "missing_data", 2), ev) is None
    assert (
        check_claim(claim("region", "West", "down", "missing_data", 0), ev)
        == "direction_not_supported"
    )
    assert check_claim(claim("region", "East", "up", "volume", 3), ev) is None

    report = _report([("region", "West", "down", "volume"), ("region", "West", "up", "volume")])
    kept, dropped = critique(report, steps)
    assert len(kept["root_causes"]) == 1 and dropped[0]["reason"] == "direction_not_supported"


def test_baseline_on_noise_and_single_slice(by_family):
    noise = baseline_report(by_family["noise_only"][0])
    assert noise["is_real_change"] is False and noise["root_causes"] == []
    sc = by_family["single_slice_drop"][0]
    assert score_report(baseline_report(sc), sc.truth)["exact_match"]


def _script(sc, extra_claims=()):
    cause = sc.truth.root_causes[0]
    claims = [
        {
            "dimension": cause.dimension,
            "value": cause.value,
            "direction": "down",
            "mechanism": "volume",
            "evidence_step": 3,
        },
        *extra_claims,
    ]
    return [
        call("test_change", metric=sc.metric),
        Reply(
            tool_calls=[
                ToolCall("c1", "check_completeness", {}),
                ToolCall("c2", "known_events", {"start": sc.current[0], "end": sc.current[1]}),
            ]
        ),
        call("contributions", metric=sc.metric, dimension="country"),
        call("contributions", metric=sc.metric, dimension=cause.dimension),
        call(
            "report",
            is_real_change="true",
            is_expected=False,
            data_issue=False,
            root_causes=json.dumps(claims),
            narrative="Driven by one slice (evidence 3).",
        ),
    ]


def test_end_to_end_episode_with_critic():
    sc = make_scenario(0, seed=0)
    assert sc.family == "single_slice_drop"
    other = next(d for d in DIMENSIONS if d != sc.truth.root_causes[0].dimension)
    bogus = {
        "dimension": other,
        "value": next(iter(DIMENSIONS[other])),
        "direction": "up",
        "mechanism": "volume",
        "evidence_step": 3,
    }
    model = FakeModel(_script(sc, [bogus]))
    events = []
    res = investigate(model, sc, emit=lambda e, **d: events.append(e))
    assert res.episode.steps[3].error and "Unknown dimension" in res.episode.steps[3].output
    assert res.raw_report["is_real_change"] is True and len(res.raw_report["root_causes"]) == 2
    assert [d["reason"] for d in res.dropped] == ["slice_not_in_evidence"]
    assert score_report(res.checked_report, sc.truth)["exact_match"]
    assert not score_report(res.raw_report, sc.truth)["exact_match"]
    assert "critic" in events
    assert "Use tools to quantify the change" in model.seen[0][1]["content"]


def test_run_rca_eval_writes_run_directory(tmp_path):
    sc = make_scenario(0, seed=0)
    run_dir = run_rca_eval(
        "t", FakeModel(_script(sc)), seeds=[0], workers=1, n_scenarios=1, runs_dir=tmp_path
    )
    for name in ("config.json", "results.jsonl", "events.jsonl", "summary.json"):
        assert (run_dir / name).exists()
    assert len(json.loads((run_dir / "config.json").read_text())["source_fingerprint"]) == 64
    rows = read_results(run_dir)
    assert len(rows) == 1 and rows[0]["score"]["exact_match"]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["exact_match"] == 1.0 and summary["critic"]["claims_dropped"] == 0
    run_rca_eval("t", FakeModel([]), seeds=[0], workers=1, n_scenarios=1, runs_dir=tmp_path)
    assert len(read_results(run_dir)) == 1

    base = run_rca_eval(
        "b", "unused", mode="baseline", seeds=[0], workers=2, n_scenarios=7, runs_dir=tmp_path
    )
    s = json.loads((base / "summary.json").read_text())
    assert s["n_items"] == 7 and "critic" not in s
    assert s["false_incident_by_family"]["expected_seasonality"]["rate"] == 1.0


def test_run_rca_eval_rejects_changed_configuration_on_resume(tmp_path):
    run_dir = run_rca_eval(
        "resume-config",
        "unused",
        mode="baseline",
        seeds=[0],
        workers=1,
        n_scenarios=1,
        scenario_seed=0,
        runs_dir=tmp_path,
    )
    config_before = (run_dir / "config.json").read_text()
    results_before = (run_dir / "results.jsonl").read_text()

    with pytest.raises(ValueError, match="configuration differs from existing artifacts"):
        run_rca_eval(
            "resume-config",
            "unused",
            mode="baseline",
            seeds=[0],
            workers=1,
            n_scenarios=1,
            scenario_seed=1,
            runs_dir=tmp_path,
        )

    assert (run_dir / "config.json").read_text() == config_before
    assert (run_dir / "results.jsonl").read_text() == results_before


def test_run_rca_eval_resume_recovers_torn_final_result_row(tmp_path):
    run_dir = run_rca_eval(
        "torn-result-resume",
        "unused",
        mode="baseline",
        seeds=[0],
        workers=1,
        n_scenarios=2,
        runs_dir=tmp_path,
    )
    results_path = run_dir / "results.jsonl"
    first_complete_row = results_path.read_bytes().splitlines(keepends=True)[0]
    results_path.write_bytes(first_complete_row + b'{"item_id":"interrupted"')

    resumed_dir = run_rca_eval(
        "torn-result-resume",
        "unused",
        mode="baseline",
        seeds=[0],
        workers=1,
        n_scenarios=2,
        runs_dir=tmp_path,
    )

    assert resumed_dir == run_dir
    assert len(read_results(run_dir)) == 2
    assert results_path.read_bytes().endswith(b"\n")
