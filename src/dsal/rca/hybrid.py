"""Hybrid investigation: deterministic analysis for arithmetic, the LLM for judgment calls.

Day 2 found the rule baseline and the LLM agent fail on opposite scenario families: the baseline is
reliable on mix shifts, clean single causes and noise; the agent is reliable on expected seasonality
and data issues. The merge keeps the baseline's verdict and root causes unless the agent judges the
change expected or a data problem.

The merge rule was designed after seeing the scenario_seed=0 results, so it must be validated on a
fresh scenario set before its score counts (see experiments/run_hybrid_validation.sh).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from dsal.rca.evaluate import read_results, score_report
from dsal.rca.scenarios import build_scenarios


def merge(llm: dict[str, Any] | None, rules: dict[str, Any]) -> dict[str, Any]:
    """Order matters: a data issue explains any pattern; otherwise an insignificant change is
    noise whatever the narrative; otherwise the agent decides whether a real change was expected."""
    if llm is None:
        return rules
    if llm.get("data_issue"):
        return llm
    if not rules.get("is_real_change"):
        return rules
    if llm.get("is_expected"):
        return llm
    return {**rules, "is_expected": False, "data_issue": False}


def _run_config(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / "config.json"
    if not path.exists():
        return {}
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return config


def evaluate_hybrid(
    llm_run: Path,
    rules_run: Path,
    n: int | None = None,
    scenario_seed: int | None = None,
) -> dict[str, Any]:
    configs = (("llm", _run_config(llm_run)), ("rules", _run_config(rules_run)))
    n_values = [(label, int(cfg["n_scenarios"])) for label, cfg in configs if "n_scenarios" in cfg]
    seed_values = [
        (label, int(cfg["scenario_seed"])) for label, cfg in configs if "scenario_seed" in cfg
    ]
    n_eff = n if n is not None else (n_values[0][1] if n_values else 40)
    seed_eff = (
        scenario_seed if scenario_seed is not None else (seed_values[0][1] if seed_values else 0)
    )
    for label, value in n_values:
        if value != n_eff:
            raise ValueError(
                f"{label} run config mismatch: expected n_scenarios={n_eff}, got n_scenarios={value}"
            )
    for label, value in seed_values:
        if value != seed_eff:
            raise ValueError(
                f"{label} run config mismatch: expected scenario_seed={seed_eff}, got scenario_seed={value}"
            )

    scenarios = build_scenarios(n_eff, seed_eff)
    truth = {sc.id: sc.truth for sc in scenarios}
    family = {sc.id: sc.family for sc in scenarios}
    llm = {(r["item_id"], r.get("seed", 0)): r.get("report") for r in read_results(llm_run)}
    rules = {(r["item_id"], r.get("seed", 0)): r.get("report") for r in read_results(rules_run)}
    keys = sorted(key for key in rules if key[0] in truth)
    scores: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    for key in keys:
        if key[0] not in truth:
            continue
        t = truth[key[0]]
        rules_report = rules[key]
        llm_report = llm.get(key)
        for name, report in (
            ("rules", rules_report),
            ("llm", llm_report),
            ("hybrid", merge(llm_report, rules_report)),
        ):
            scores[name][key] = score_report(report, t)

    def block(
        scored: dict[tuple[str, int], dict[str, Any]],
        paired_keys: list[tuple[str, int]],
    ) -> dict[str, Any]:
        tp = sum(scored[key]["tp"] for key in paired_keys)
        claims = sum(scored[key]["n_claims"] for key in paired_keys)
        found = sum(scored[key]["n_truth"] - scored[key]["fn"] for key in paired_keys)
        truths = sum(scored[key]["n_truth"] for key in paired_keys)
        return {
            "exact_match": round(
                sum(scored[key]["exact_match"] for key in paired_keys) / len(paired_keys), 4
            ),
            "precision": round(tp / claims, 4) if claims else None,
            "recall": round(found / truths, 4) if truths else None,
        }

    fams = sorted({family[item_id] for item_id, _ in keys})
    return {
        name: {
            "overall": block(scored, keys),
            **{fam: block(scored, [key for key in keys if family[key[0]] == fam]) for fam in fams},
        }
        for name, scored in scores.items()
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(evaluate_hybrid(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
