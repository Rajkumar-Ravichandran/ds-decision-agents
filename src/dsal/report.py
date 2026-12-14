"""Markdown summaries of decision-agent runs, one table per agent type."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dsal.paths import RUNS_DIR
from dsal.run_paths import run_directory, run_file


def _pct(x: Any) -> str:
    if isinstance(x, dict):
        x = x.get("value", x.get("rate"))
    return "-" if x is None else f"{100 * float(x):.1f}"


def _ci(x: Any) -> str:
    if isinstance(x, dict):
        x = x.get("ci95_items") or x.get("ci95")
    return "-" if not x else f"{100 * x[0]:.1f}-{100 * x[1]:.1f}"


def _kind(summary: dict[str, Any]) -> str:
    if "false_ship_rate" in summary:
        return "abtest"
    if "strategy_valid_rate" in summary:
        return "causal"
    if "exact_match" in summary:
        return "rca"
    return "unknown"


def report(runs: list[str], runs_dir: Path = RUNS_DIR) -> str:
    rows: dict[str, list[str]] = {"abtest": [], "causal": [], "rca": []}
    run_dirs = {name: run_directory(runs_dir, name) for name in runs}
    summaries = {name: run_file(directory, "summary.json") for name, directory in run_dirs.items()}
    missing = [name for name in runs if not summaries[name].is_file()]
    if missing:
        names = ", ".join(repr(name) for name in missing)
        raise FileNotFoundError(f"Missing summary.json for requested run(s): {names}")

    for name in runs:
        f = summaries[name]
        s = json.loads(f.read_text())
        kind = _kind(s)
        if kind == "abtest":
            rows[kind].append(
                f"| {name} | {s['n_items']} | {_pct(s['accuracy'])} | {_ci(s.get('ci95_items'))} "
                f"| {_pct(s.get('false_ship_rate'))} | {s.get('mean_steps', '-')} |"
            )
        elif kind == "causal":
            rows[kind].append(
                f"| {name} | {s['n_items']} | {_pct(s['accuracy'])} | {_ci(s['accuracy'])} "
                f"| {_pct(s.get('abstention_recall'))} | {_pct(s.get('coverage'))} |"
            )
        elif kind == "rca":
            rows[kind].append(
                f"| {name} | {s['n_items']} | {_pct(s['exact_match'])} "
                f"| {_ci(s.get('exact_match_ci95'))} | {_pct(s.get('precision'))} "
                f"| {_pct(s.get('recall'))} | {_pct(s.get('false_incident_rate'))} |"
            )
    headers = {
        "abtest": "| run | scenarios | accuracy % | 95% CI | false-ship % | steps |\n|---|---|---|---|---|---|",
        "causal": "| run | scenarios | accuracy % | 95% CI | abstention recall % | CI coverage % |\n|---|---|---|---|---|---|",
        "rca": "| run | scenarios | exact match % | 95% CI | precision % | recall % | false incidents % |\n|---|---|---|---|---|---|---|",
    }
    parts = []
    for kind in ("abtest", "rca", "causal"):
        if rows[kind]:
            parts.append(f"### {kind}\n\n{headers[kind]}\n" + "\n".join(rows[kind]))
    return "\n\n".join(parts) + "\n"
