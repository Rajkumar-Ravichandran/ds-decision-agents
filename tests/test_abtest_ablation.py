import json

import pytest

from dsal.abtest.ablation import compare_run_directories


def _make_run(path, style, rows, **config_updates):
    path.mkdir()
    config = {
        "kind": "abtest",
        "model": "ollama_chat/qwen3.5:4b",
        "source_fingerprint": "a" * 64,
        "seeds": [0],
        "n_scenarios": 2,
        "scenario_seed": 0,
        "temperature": 0.0,
        "max_steps": 16,
        "workers": 1,
        "python_version": "3.15.3",
        "litellm_version": "test-version",
        "model_revision": "test-digest",
        "prompt_style": style,
        **config_updates,
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "results.jsonl").write_text(
        "".join(json.dumps({"prompt_style": style, **row}) + "\n" for row in rows),
        encoding="utf-8",
    )


def _rows(correct_ship=True, correct_stop=False):
    return [
        {
            "scenario_id": "clean_win-00",
            "seed": 0,
            "truth": "ship",
            "decision": "ship" if correct_ship else "stop",
            "acceptable": ["ship"],
            "family": "clean_win",
            "rules_correct": True,
            "correct": correct_ship,
            "false_ship": False,
            "plan_frozen": True,
            "gate_refusals": 0,
            "citation_validity": 1.0,
            "n_steps": 8,
            "latency_s": 5.0,
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "stopped_reason": "final",
        },
        {
            "scenario_id": "clean_null-00",
            "seed": 0,
            "truth": "stop",
            "decision": "stop" if correct_stop else "ship",
            "acceptable": ["stop"],
            "family": "clean_null",
            "rules_correct": True,
            "correct": correct_stop,
            "false_ship": not correct_stop,
            "plan_frozen": True,
            "gate_refusals": 0,
            "citation_validity": 1.0,
            "n_steps": 8,
            "latency_s": 6.0,
            "prompt_tokens": 120,
            "completion_tokens": 40,
            "stopped_reason": "final",
        },
    ]


def test_comparison_uses_paired_scenario_bootstrap_and_safety_rates(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    _make_run(guided, "guided", _rows(correct_stop=False))
    _make_run(unprescribed, "unprescribed", _rows(correct_stop=True))

    report = compare_run_directories(guided, unprescribed)

    assert report["scenario_count"] == 2
    assert report["paired_decision_count"] == 2
    assert report["primary_accuracy"]["guided"] == 0.5
    assert report["primary_accuracy"]["unprescribed"] == 1.0
    assert report["primary_accuracy"]["difference_unprescribed_minus_guided"]["diff"] == 0.5
    assert set(report["primary_accuracy"]["difference_unprescribed_minus_guided"]) == {
        "diff",
        "lo",
        "hi",
    }
    assert report["false_ship_rate_nonship_cases"]["guided"] == 1.0
    assert report["false_ship_rate_nonship_cases"]["unprescribed"] == 0.0
    assert "does not test shell access" in report["limits"][1]


def test_comparison_reports_paired_scenario_intervals_for_safety_and_efficiency(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    guided_rows = _rows()
    unprescribed_rows = _rows()
    unprescribed_rows[0]["n_steps"] = 10
    unprescribed_rows[1]["n_steps"] = 4
    unprescribed_rows[0]["latency_s"] = 6.0
    unprescribed_rows[1]["latency_s"] = 8.0
    unprescribed_rows[0]["prompt_tokens"] = 120
    unprescribed_rows[1]["completion_tokens"] = 60
    _make_run(guided, "guided", guided_rows)
    _make_run(unprescribed, "unprescribed", unprescribed_rows)

    report = compare_run_directories(guided, unprescribed)

    paired = report["safety_and_efficiency"]["paired_difference_unprescribed_minus_guided"]
    assert paired["bootstrap_unit"] == "scenario; model seeds averaged within each scenario"
    assert paired["mean_steps"]["diff"] == -1.0
    assert paired["mean_latency_s"]["diff"] == 1.5
    assert paired["mean_total_tokens"]["diff"] == 20.0
    assert set(paired["mean_total_tokens"]) == {"diff", "lo", "hi"}


def test_efficiency_bootstrap_averages_model_seeds_within_scenario(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    guided_rows = _rows()
    unprescribed_rows = _rows()
    guided_second_seed = _rows()
    unprescribed_second_seed = _rows()
    for rows in (guided_second_seed, unprescribed_second_seed):
        for row in rows:
            row["seed"] = 1
    guided_rows[0]["n_steps"], guided_second_seed[0]["n_steps"] = 1, 3
    unprescribed_rows[0]["n_steps"], unprescribed_second_seed[0]["n_steps"] = 5, 9
    guided_rows[1]["n_steps"], guided_second_seed[1]["n_steps"] = 5, 7
    unprescribed_rows[1]["n_steps"], unprescribed_second_seed[1]["n_steps"] = 3, 5
    _make_run(guided, "guided", guided_rows + guided_second_seed, seeds=[0, 1])
    _make_run(
        unprescribed,
        "unprescribed",
        unprescribed_rows + unprescribed_second_seed,
        seeds=[0, 1],
    )

    report = compare_run_directories(guided, unprescribed)

    difference = report["safety_and_efficiency"]["paired_difference_unprescribed_minus_guided"]
    assert difference["mean_steps"]["diff"] == 1.5
    assert difference["mean_steps"]["lo"] <= -2.0
    assert difference["mean_steps"]["hi"] >= 5.0


def test_comparison_pairs_multiple_model_seeds_within_each_scenario(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    guided_rows = _rows(correct_stop=False) + _rows(correct_stop=True)
    unprescribed_rows = _rows(correct_stop=True) + _rows(correct_ship=False, correct_stop=True)
    for rows in (guided_rows, unprescribed_rows):
        for row in rows[2:]:
            row["seed"] = 1
    _make_run(guided, "guided", guided_rows, seeds=[0, 1])
    _make_run(unprescribed, "unprescribed", unprescribed_rows, seeds=[0, 1])

    report = compare_run_directories(guided, unprescribed)

    assert report["scenario_count"] == 2
    assert report["paired_decision_count"] == 4
    assert report["seeds"] == [0, 1]
    assert report["primary_accuracy"]["guided"] == 0.75
    assert report["primary_accuracy"]["unprescribed"] == 0.75
    assert report["primary_accuracy"]["difference_unprescribed_minus_guided"]["diff"] == 0.0


@pytest.mark.parametrize(
    ("guided_style", "unprescribed_style", "message"),
    [
        ("unprescribed", "unprescribed", "guided run must use"),
        ("guided", "guided", "comparison run must use"),
    ],
)
def test_comparison_rejects_wrong_run_styles(tmp_path, guided_style, unprescribed_style, message):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    _make_run(guided, guided_style, _rows())
    _make_run(unprescribed, unprescribed_style, _rows())

    with pytest.raises(ValueError, match=message):
        compare_run_directories(guided, unprescribed)


def test_comparison_rejects_mismatched_models(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    _make_run(guided, "guided", _rows())
    _make_run(unprescribed, "unprescribed", _rows(), model="different-model")

    with pytest.raises(ValueError, match="configurations differ for model"):
        compare_run_directories(guided, unprescribed)


def test_comparison_rejects_different_source_fingerprints(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    _make_run(guided, "guided", _rows())
    _make_run(unprescribed, "unprescribed", _rows(), source_fingerprint="b" * 64)

    with pytest.raises(ValueError, match="configurations differ for source_fingerprint"):
        compare_run_directories(guided, unprescribed)


@pytest.mark.parametrize("fingerprint", [None, "", "g" * 64, "a" * 63])
def test_comparison_rejects_missing_or_invalid_source_fingerprint(tmp_path, fingerprint):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    _make_run(guided, "guided", _rows(), source_fingerprint=fingerprint)
    _make_run(unprescribed, "unprescribed", _rows())

    with pytest.raises(ValueError, match="source_fingerprint must be"):
        compare_run_directories(guided, unprescribed)


def test_comparison_rejects_rules_baseline_as_prompt_experiment(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    _make_run(guided, "guided", _rows(), model="rules")
    _make_run(unprescribed, "unprescribed", _rows(), model="rules")

    with pytest.raises(ValueError, match="requires an LLM model"):
        compare_run_directories(guided, unprescribed)


def test_comparison_rejects_incomplete_paired_results(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    _make_run(guided, "guided", _rows())
    _make_run(unprescribed, "unprescribed", _rows()[:1])

    with pytest.raises(ValueError, match="not paired"):
        compare_run_directories(guided, unprescribed)


@pytest.mark.parametrize(
    ("config_updates", "message"),
    [
        ({"seeds": []}, "seeds must be a non-empty list"),
        ({"seeds": [0, 0]}, "seeds must be a non-empty list"),
        ({"workers": 0}, "workers must be a positive integer"),
        ({"max_steps": -1}, "max_steps must be a positive integer"),
        ({"n_scenarios": 0}, "n_scenarios must be a positive integer"),
    ],
)
def test_comparison_rejects_invalid_run_configuration(tmp_path, config_updates, message):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    _make_run(guided, "guided", _rows(), **config_updates)
    _make_run(unprescribed, "unprescribed", _rows(), **config_updates)

    with pytest.raises(ValueError, match=message):
        compare_run_directories(guided, unprescribed)


def test_comparison_rejects_scenario_ids_outside_configured_design(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    invalid_rows = _rows()
    invalid_rows[0]["scenario_id"] = "unknown-00"
    _make_run(guided, "guided", invalid_rows)
    _make_run(unprescribed, "unprescribed", invalid_rows)

    with pytest.raises(ValueError, match="scenario IDs do not match"):
        compare_run_directories(guided, unprescribed)


def test_comparison_rejects_internally_inconsistent_scoring(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    inconsistent = _rows()
    inconsistent[0]["decision"] = "stop"
    _make_run(guided, "guided", inconsistent)
    _make_run(unprescribed, "unprescribed", _rows())

    with pytest.raises(ValueError, match="scored result fields are inconsistent"):
        compare_run_directories(guided, unprescribed)


def test_comparison_rejects_model_or_tool_crashes(tmp_path):
    guided, unprescribed = tmp_path / "guided", tmp_path / "unprescribed"
    failed_rows = _rows()
    failed_rows[0]["stopped_reason"] = "crash"
    _make_run(guided, "guided", failed_rows)
    _make_run(unprescribed, "unprescribed", _rows())

    with pytest.raises(ValueError, match="model/tool crash makes this run invalid"):
        compare_run_directories(guided, unprescribed)
