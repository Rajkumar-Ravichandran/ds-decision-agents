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


def evaluate_hybrid(
    llm_run: Path, rules_run: Path, n: int = 40, scenario_seed: int = 0
) -> dict[str, Any]:
    truth = {sc.id: sc.truth for sc in build_scenarios(n, scenario_seed)}
    family = {sc.id: sc.family for sc in build_scenarios(n, scenario_seed)}
    llm = {r["item_id"]: r.get("report") for r in read_results(llm_run)}
    rules = {r["item_id"]: r.get("report") for r in read_results(rules_run)}
    scores: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for item, t in truth.items():
        if item not in rules:
            continue
        for name, report in (
            ("rules", rules[item]),
            ("llm", llm.get(item)),
            ("hybrid", merge(llm.get(item), rules[item])),
        ):
            scores[name][item] = score_report(report, t)

    def block(s: dict[str, dict[str, Any]], items: list[str]) -> dict[str, Any]:
        tp = sum(s[i]["tp"] for i in items)
        claims = sum(s[i]["n_claims"] for i in items)
        found = sum(s[i]["n_truth"] - s[i]["fn"] for i in items)
        truths = sum(s[i]["n_truth"] for i in items)
        return {
            "exact_match": round(sum(s[i]["exact_match"] for i in items) / len(items), 4),
            "precision": round(tp / claims, 4) if claims else None,
            "recall": round(found / truths, 4) if truths else None,
        }

    items = sorted(scores["rules"])
    fams = sorted({family[i] for i in items})
    return {
        name: {
            "overall": block(s, items),
            **{f: block(s, [i for i in items if family[i] == f]) for f in fams},
        }
        for name, s in scores.items()
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(evaluate_hybrid(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
