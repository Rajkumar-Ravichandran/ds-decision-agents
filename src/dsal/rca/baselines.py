"""Deterministic investigation baselines beyond the single top contributor.

`multi_cause_report` looks for slices that stand out within their own dimension. A slice that
caused the change moved far more than its siblings. When a cause in another dimension spills over,
every value of a dimension moves about equally, so nothing stands out there. This finds several
independent causes without attributing spillover, which the single top-contributor baseline cannot.
Rate metrics keep the top-contributor rule (shift-share contributions already separate mix from
rate).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dsal.rca import tools as T
from dsal.rca.agent import baseline_report
from dsal.rca.scenarios import ADDITIVE_METRICS, ALPHA, DIMENSIONS, Scenario

MIN_EXCESS_PCT = 10.0
SPREAD_MULTIPLE = 4.0
MIN_SHARE = 0.15
RELATIVE_EXCESS = 0.5
MAX_CAUSES = 3


def _holm_significant_slices(sc: Scenario, metric: str) -> set[tuple[str, str]]:
    """Return slice hypotheses that pass Holm family-wise correction across the full scan."""
    tests = []
    for dim, values in DIMENSIONS.items():
        for value in values:
            p_value = T.significance(sc, metric, dim, value)["p_value"]
            if p_value is not None:
                tests.append((float(p_value), dim, value))

    ordered = sorted(tests)
    accepted: set[tuple[str, str]] = set()
    n_tests = len(ordered)
    for rank, (p_value, dim, value) in enumerate(ordered):
        if p_value > ALPHA / (n_tests - rank):
            break
        accepted.add((dim, value))
    return accepted


def standout_slices(sc: Scenario, metric: str) -> list[dict[str, Any]]:
    """Per dimension, values whose % change exceeds their siblings' by a robust margin."""
    sig = T.significance(sc, metric)
    supported = _holm_significant_slices(sc, metric)
    total = (sig["current"] or 0.0) - (sig["baseline"] or 0.0)
    found = []
    for dim in DIMENSIONS:
        rows = [r for r in T.contributions(sc, metric, dim)["rows"] if r["pct_change"] is not None]
        if len(rows) < 3:
            continue
        for r in rows:
            if (dim, r["value"]) not in supported:
                continue
            others = np.array([o["pct_change"] for o in rows if o is not r])
            median = float(np.median(others))
            spread = float(np.median(np.abs(others - median))) or 1e-9
            excess = r["pct_change"] - median
            share = (r["contribution"] or 0.0) / total if total else 0.0
            if abs(excess) >= max(MIN_EXCESS_PCT, SPREAD_MULTIPLE * spread) and share >= MIN_SHARE:
                found.append({**r, "excess_pct": round(excess, 3), "share": round(share, 3)})
    if found:
        # Real causes stand out by tens of points; spillover and noise by a few. Keep slices that
        # stand out at least half as much as the strongest one.
        top = max(abs(r["excess_pct"]) for r in found)
        found = [r for r in found if abs(r["excess_pct"]) >= RELATIVE_EXCESS * top]
    found.sort(key=lambda r: abs(r["contribution"] or 0.0), reverse=True)
    return found[:MAX_CAUSES]


def multi_cause_report(sc: Scenario) -> dict[str, Any]:
    single = baseline_report(sc)
    if not single["is_real_change"] or sc.metric not in ADDITIVE_METRICS:
        return single
    slices = standout_slices(sc, sc.metric)
    if not slices:
        return single
    causes = [
        {
            "dimension": r["dimension"],
            "value": r["value"],
            "direction": "up" if (r["contribution"] or 0.0) > 0 else "down",
            "mechanism": "volume",
            "evidence_step": None,
        }
        for r in slices
    ]
    p = T.significance(sc, sc.metric)["p_value"]
    names = ", ".join(f"{c['dimension']}={c['value']}" for c in causes)
    return {
        **single,
        "root_causes": causes,
        "narrative": f"Significant (p={p}, alpha={ALPHA}); slices standing out within their "
        f"dimension: {names}.",
    }
