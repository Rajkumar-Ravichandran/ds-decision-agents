import json

import pytest

from dsal.rca.hybrid import evaluate_hybrid
from dsal.rca.scenarios import build_scenarios


def _write_run(path, config, rows=()):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    (path / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _report(scenario, *, correct):
    truth = scenario.truth
    return {
        "is_real_change": truth.is_real_change if correct else False,
        "is_expected": truth.is_expected if correct else False,
        "data_issue": truth.is_data_issue if correct else False,
        "root_causes": [
            {
                "dimension": cause.dimension,
                "value": cause.value,
                "direction": cause.direction,
                "mechanism": cause.mechanism,
            }
            for cause in truth.root_causes
        ]
        if correct
        else [],
    }


def test_hybrid_rejects_run_config_mismatch(tmp_path):
    llm_run = tmp_path / "llm"
    rules_run = tmp_path / "rules"
    _write_run(llm_run, {"n_scenarios": 1, "scenario_seed": 0})
    _write_run(rules_run, {"n_scenarios": 2, "scenario_seed": 0})

    with pytest.raises(ValueError, match="rules run config mismatch: expected n_scenarios=1"):
        evaluate_hybrid(llm_run, rules_run)


def test_hybrid_pairs_seeded_runs_and_counts_missing_llm_results(tmp_path):
    scenario = build_scenarios(1, 0)[0]
    llm_run = tmp_path / "llm"
    rules_run = tmp_path / "rules"
    config = {"n_scenarios": 1, "scenario_seed": 0, "seeds": [0, 1]}
    _write_run(
        llm_run,
        config,
        [{"item_id": scenario.id, "seed": 0, "report": _report(scenario, correct=True)}],
    )
    _write_run(
        rules_run,
        config,
        [
            {"item_id": scenario.id, "seed": 0, "report": _report(scenario, correct=True)},
            {"item_id": scenario.id, "seed": 1, "report": _report(scenario, correct=False)},
        ],
    )

    report = evaluate_hybrid(llm_run, rules_run)

    assert report["llm"]["overall"]["exact_match"] == 0.5
    assert report["hybrid"]["overall"]["exact_match"] == 0.5
