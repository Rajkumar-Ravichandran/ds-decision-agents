"""Metric investigation ("why did revenue drop?") graded against planted root causes."""

from dsal.rca.agent import RCAResult, baseline_report, critique, investigate
from dsal.rca.evaluate import run_rca_eval, score_report, summarize
from dsal.rca.scenarios import FAMILIES, Scenario, build_scenarios, make_scenario

__all__ = [
    "FAMILIES",
    "RCAResult",
    "Scenario",
    "baseline_report",
    "build_scenarios",
    "critique",
    "investigate",
    "make_scenario",
    "run_rca_eval",
    "score_report",
    "summarize",
]
