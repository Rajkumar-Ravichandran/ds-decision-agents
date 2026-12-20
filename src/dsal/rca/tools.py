"""Deterministic investigation tools over one scenario. They return numbers, never conclusions.

Every function returns a JSON-serializable dict. Aggregation runs in DuckDB over the scenario's
`daily` table; the current window is the last week and the baseline window the week before it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dsal.rca.scenarios import (
    ADDITIVE_METRICS,
    CELLS,
    DIMENSIONS,
    METRICS,
    N_WEEKS,
    RATE_METRICS,
    Scenario,
)

Filters = dict[str, str]
_SUMS = ["sessions", "orders", "revenue"]


def _num(x: Any) -> float | None:
    x = float(x)
    return None if not math.isfinite(x) else float(f"{x:.6g}")


def _check(metric: str | None = None, dims: list[str] | tuple[str, ...] = ()) -> None:
    if metric is not None and metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}. Use one of {METRICS}.")
    for d in dims:
        if d not in DIMENSIONS:
            raise ValueError(f"Unknown dimension {d!r}. Use one of {list(DIMENSIONS)}.")


def _slice(dimension: str | None, value: str | None) -> Filters:
    if dimension is None and value is None:
        return {}
    if dimension is None or value is None:
        raise ValueError("Pass both dimension and value, or neither.")
    _check(dims=[dimension])
    if value not in DIMENSIONS[dimension]:
        raise ValueError(
            f"Unknown {dimension} {value!r}. Use one of {list(DIMENSIONS[dimension])}."
        )
    return {dimension: value}


def _agg(sc: Scenario, by: list[str], filters: Filters | None = None) -> pd.DataFrame:
    filters = filters or {}
    _check(dims=[*[b for b in by if b not in ("week", "date")], *filters])
    exprs = {
        "week": f"CAST(date_diff('day', DATE '{sc.start}', CAST(date AS DATE)) // 7 AS INTEGER)",
        "date": "CAST(date AS DATE)",
    }
    select = [f"{exprs.get(b, b)} AS {b}" for b in by]
    sums = ", ".join(f"SUM({c}) AS {c}" for c in _SUMS)
    where = " AND ".join([f"{d} = ?" for d in filters] or ["TRUE"])
    sql = f"SELECT {', '.join([*select, sums])} FROM daily WHERE {where}"
    if by:
        sql += f" GROUP BY {', '.join(by)} ORDER BY {', '.join(by)}"
    with sc.connect() as con:
        return con.execute(sql, [str(v) for v in filters.values()]).df()


def _value(df: pd.DataFrame, metric: str) -> pd.Series:
    if metric in ADDITIVE_METRICS:
        return df[metric].astype(float)
    num, den = RATE_METRICS[metric]
    return df[num].astype(float) / df[den].astype(float).replace(0, np.nan)


def _two_windows(
    sc: Scenario, dimension: str, filters: Filters | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = _agg(sc, ["week", dimension], filters)
    values = list(DIMENSIONS[dimension])
    out = []
    for week in (N_WEEKS - 2, N_WEEKS - 1):
        w = df[df.week == week].set_index(dimension)[_SUMS]
        out.append(w.reindex(values, fill_value=0).astype(float))
    return out[0], out[1]


def shift_share(
    num0: np.ndarray, den0: np.ndarray, num1: np.ndarray, den1: np.ndarray
) -> dict[str, Any]:
    """Standard shift-share of a ratio R = sum(num) / sum(den) across segments.

    With weights w = den / sum(den) and segment rates r = num / den:
    R1 - R0 = sum(w0 * dr) + sum(dw * r0) + sum(dw * dr) = rate + mix + interaction, exactly.
    """
    try:
        num0, den0, num1, den1 = (
            np.asarray(a, dtype=float) for a in (num0, den0, num1, den1)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("shift-share inputs must be numeric arrays") from exc
    arrays = (num0, den0, num1, den1)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("shift-share inputs must be one-dimensional")
    if not len(num0) or any(array.shape != num0.shape for array in arrays[1:]):
        raise ValueError("shift-share inputs must have the same non-zero length")
    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("shift-share inputs must contain only finite values")
    if np.any(den0 < 0) or np.any(den1 < 0):
        raise ValueError("shift-share denominators must be non-negative")
    with np.errstate(over="ignore", invalid="ignore"):
        total_den0, total_den1 = den0.sum(), den1.sum()
    if not np.isfinite(total_den0) or total_den0 <= 0:
        raise ValueError("baseline denominator total must be positive and finite")
    if not np.isfinite(total_den1) or total_den1 <= 0:
        raise ValueError("current denominator total must be positive and finite")
    w0, w1 = den0 / total_den0, den1 / total_den1
    r0 = np.divide(num0, den0, out=np.zeros_like(num0), where=den0 > 0)
    r1 = np.divide(num1, den1, out=np.zeros_like(num1), where=den1 > 0)
    rate, mix, inter = w0 * (r1 - r0), (w1 - w0) * r0, (w1 - w0) * (r1 - r0)
    return {
        "w0": w0,
        "w1": w1,
        "r0": r0,
        "r1": r1,
        "rate": rate,
        "mix": mix,
        "interaction": inter,
        "total": num1.sum() / den1.sum() - num0.sum() / den0.sum(),
    }


def metric_series(
    sc: Scenario,
    metric: str,
    dimension: str | None = None,
    value: str | None = None,
    grain: str = "week",
) -> dict[str, Any]:
    _check(metric)
    filters = _slice(dimension, value)
    if grain == "week":
        df = _agg(sc, ["week"], filters)
        start = pd.Timestamp(sc.start)
        points = [
            {"period": (start + pd.Timedelta(weeks=int(w))).strftime("%Y-%m-%d"), "value": _num(v)}
            for w, v in zip(df.week, _value(df, metric), strict=True)
        ]
    elif grain == "day":
        df = _agg(sc, ["date"], filters)
        df = df[pd.to_datetime(df.date) > pd.Timestamp(sc.current[1]) - pd.Timedelta(days=28)]
        points = [
            {"period": pd.Timestamp(d).strftime("%Y-%m-%d"), "value": _num(v)}
            for d, v in zip(df.date, _value(df, metric), strict=True)
        ]
    else:
        raise ValueError("grain must be 'week' or 'day' (day returns the last 28 days).")
    return {"metric": metric, "slice": filters or None, "grain": grain, "points": points}


def significance(
    sc: Scenario, metric: str, dimension: str | None = None, value: str | None = None
) -> dict[str, Any]:
    """Current week vs baseline week, judged against prior week-over-week variability.

    The statistic is the log ratio of current to baseline; its reference distribution is the
    log ratios of consecutive earlier weeks, used as a t prediction interval.
    """
    _check(metric)
    filters = _slice(dimension, value)
    weekly = _agg(sc, ["week"], filters).set_index("week").reindex(range(N_WEEKS), fill_value=0)
    vals = _value(weekly, metric).to_numpy(dtype=float)
    out: dict[str, Any] = {
        "metric": metric,
        "slice": filters or None,
        "baseline_window": list(sc.baseline),
        "current_window": list(sc.current),
        "baseline": _num(vals[-2]),
        "current": _num(vals[-1]),
        "pct_change": _num(100 * (vals[-1] / vals[-2] - 1)) if vals[-2] > 0 else None,
    }
    if not np.all(np.isfinite(vals)) or np.any(vals <= 0):
        return {**out, "p_value": None, "note": "zero or undefined weeks; test not computed"}
    logs = np.log(vals)
    hist = np.diff(logs[:-1])
    obs = logs[-1] - logs[-2]
    n = len(hist)
    sd = float(hist.std(ddof=1))
    t = (obs - hist.mean()) / (sd * math.sqrt(1 + 1 / n))
    return {
        **out,
        "log_ratio": _num(obs),
        "history_weeks": n,
        "history_mean_log_ratio": _num(hist.mean()),
        "history_sd_log_ratio": _num(sd),
        "t_stat": _num(t),
        "p_value": _num(2 * stats.t.sf(abs(t), df=n - 1)),
        "method": "t prediction interval on week-over-week log ratios",
    }


def contributions(
    sc: Scenario, metric: str, dimension: str, filters: Filters | None = None
) -> dict[str, Any]:
    """Change from baseline to current week, attributed to each value of one dimension.

    Additive metrics: contribution is the slice's own delta. Rate metrics: contribution is the
    slice's shift-share term (rate + mix + interaction), so contributions sum to the total change.
    """
    _check(metric, [dimension])
    b, c = _two_windows(sc, dimension, filters)
    rows: list[dict[str, Any]] = []
    if metric in ADDITIVE_METRICS:
        base_total, cur_total = b[metric].sum(), c[metric].sum()
        total = cur_total - base_total
        for v in b.index:
            delta = c.at[v, metric] - b.at[v, metric]
            rows.append(
                {
                    "dimension": dimension,
                    "value": v,
                    "baseline": _num(b.at[v, metric]),
                    "current": _num(c.at[v, metric]),
                    "delta": _num(delta),
                    "pct_change": _num(100 * delta / b.at[v, metric]) if b.at[v, metric] else None,
                    "contribution": _num(delta),
                    "share_of_change": _num(delta / total) if total else None,
                }
            )
    else:
        num, den = RATE_METRICS[metric]
        ss = shift_share(b[num], b[den], c[num], c[den])
        base_total = b[num].sum() / b[den].sum()
        cur_total = c[num].sum() / c[den].sum()
        total = ss["total"]
        effect = ss["rate"] + ss["mix"] + ss["interaction"]
        for i, v in enumerate(b.index):
            r0, r1 = ss["r0"][i], ss["r1"][i]
            rows.append(
                {
                    "dimension": dimension,
                    "value": v,
                    "baseline": _num(r0),
                    "current": _num(r1),
                    "delta": _num(r1 - r0),
                    "pct_change": _num(100 * (r1 / r0 - 1)) if r0 else None,
                    "share_baseline": _num(ss["w0"][i]),
                    "share_current": _num(ss["w1"][i]),
                    "share_change": _num(ss["w1"][i] - ss["w0"][i]),
                    "contribution": _num(effect[i]),
                    "share_of_change": _num(effect[i] / total) if total else None,
                }
            )
    rows.sort(key=lambda r: -abs(r["contribution"] or 0.0))
    return {
        "metric": metric,
        "dimension": dimension,
        "filters": filters or None,
        "baseline_total": _num(base_total),
        "current_total": _num(cur_total),
        "total_change": _num(total),
        "rows": rows,
    }


def decompose(
    sc: Scenario, metric: str, dimension: str, filters: Filters | None = None
) -> dict[str, Any]:
    _check(metric, [dimension])
    if metric not in RATE_METRICS:
        raise ValueError(
            f"Rate/mix decomposition needs a rate metric ({list(RATE_METRICS)}); "
            f"use contributions for {metric}."
        )
    num, den = RATE_METRICS[metric]
    b, c = _two_windows(sc, dimension, filters)
    ss = shift_share(b[num], b[den], c[num], c[den])
    rows = [
        {
            "dimension": dimension,
            "value": v,
            "share_baseline": _num(ss["w0"][i]),
            "share_current": _num(ss["w1"][i]),
            "share_change": _num(ss["w1"][i] - ss["w0"][i]),
            "rate_baseline": _num(ss["r0"][i]),
            "rate_current": _num(ss["r1"][i]),
            "rate_change": _num(ss["r1"][i] - ss["r0"][i]),
            "rate_effect": _num(ss["rate"][i]),
            "mix_effect": _num(ss["mix"][i]),
            "interaction": _num(ss["interaction"][i]),
        }
        for i, v in enumerate(b.index)
    ]
    return {
        "metric": metric,
        "dimension": dimension,
        "weight": den,
        "filters": filters or None,
        "baseline_total": _num(b[num].sum() / b[den].sum()),
        "current_total": _num(c[num].sum() / c[den].sum()),
        "total_change": _num(ss["total"]),
        "rate_effect": _num(ss["rate"].sum()),
        "mix_effect": _num(ss["mix"].sum()),
        "interaction": _num(ss["interaction"].sum()),
        "rows": rows,
    }


def drilldown(sc: Scenario, metric: str, dimension: str, value: str, by: str) -> dict[str, Any]:
    filters = _slice(dimension, value)
    if by == dimension:
        raise ValueError("Drill down by a different dimension than the slice.")
    return {"slice": filters, **contributions(sc, metric, by, filters)}


def known_events(sc: Scenario, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    lo = pd.Timestamp(start) if start else pd.Timestamp.min
    hi = pd.Timestamp(end) if end else pd.Timestamp.max
    categories = {"internal_change", "planned_promotion", "promotion", "public_holiday"}
    metrics = {"sessions", "orders", "revenue", "conversion_rate", "aov"}
    events = [
        {
            "category": e.category if e.category in categories else "unknown",
            "start": e.start,
            "end": e.end,
            "expected_metrics": [m for m in e.expected_metrics if m in metrics],
            "expected_direction": e.expected_direction
            if e.expected_direction in {"up", "down"}
            else "unknown",
        }
        for e in sc.events
        if pd.Timestamp(e.start) <= hi and pd.Timestamp(e.end) >= lo
    ]
    return {"start": start, "end": end, "events": sorted(events, key=lambda e: e["start"])}


def data_completeness(sc: Scenario) -> dict[str, Any]:
    """Row counts against the full date x dimension grid over the baseline and current weeks."""
    dates = pd.date_range(sc.baseline[0], sc.current[1], freq="D")
    dims = list(DIMENSIONS)
    with sc.connect() as con:
        df = con.execute(
            f"SELECT CAST(date AS DATE) AS date, {', '.join(dims)}, COUNT(*) AS n FROM daily "
            f"WHERE CAST(date AS DATE) >= DATE '{sc.baseline[0]}' GROUP BY ALL"
        ).df()
    df["date"] = pd.to_datetime(df.date)
    expected = len(CELLS)
    per_day = df.groupby("date").n.sum().reindex(dates, fill_value=0)
    days = [
        {"date": d.strftime("%Y-%m-%d"), "rows": int(n), "missing_rows": int(expected - n)}
        for d, n in per_day.items()
    ]
    incomplete = []
    for dim in dims:
        per_value = expected // len(DIMENSIONS[dim])
        grid = df.groupby(["date", dim]).n.sum().unstack(dim)
        grid = grid.reindex(index=dates, columns=list(DIMENSIONS[dim])).fillna(0)
        for v in grid.columns:
            missing = per_value - grid[v]
            bad = missing[missing > 0]
            if len(bad):
                incomplete.append(
                    {
                        "dimension": dim,
                        "value": v,
                        "missing_days": [d.strftime("%Y-%m-%d") for d in bad.index],
                        "missing_rows": int(bad.sum()),
                        "missing_share_on_those_days": _num(bad.sum() / (per_value * len(bad))),
                    }
                )
    incomplete.sort(key=lambda r: (-(r["missing_share_on_those_days"] or 0), -r["missing_rows"]))
    return {
        "window": [sc.baseline[0], sc.current[1]],
        "expected_rows_per_day": expected,
        "days": days,
        "incomplete_slices": incomplete,
    }
