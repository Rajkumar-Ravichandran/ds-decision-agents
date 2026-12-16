"""Metric investigation scenarios: a daily fact table, a comparison window, and planted truth.

Each scenario is a pure function of (seed, index). The truth lives on the Scenario object only; the
fact table and the tools never expose it. Planted effects are rejection-sampled so the truth agrees
with the significance tool: real families are significant, noise_only is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import duckdb
import numpy as np
import pandas as pd

FAMILIES = [
    "single_slice_drop",
    "two_causes",
    "mix_shift",
    "rate_change",
    "expected_seasonality",
    "noise_only",
    "data_quality",
]
DIMENSIONS: dict[str, dict[str, float]] = {
    "region": {"North": 0.22, "South": 0.28, "East": 0.27, "West": 0.23},
    "channel": {"web": 0.5, "app": 0.35, "marketplace": 0.15},
    "category": {"electronics": 0.25, "home": 0.3, "apparel": 0.3, "beauty": 0.15},
    "segment": {"consumer": 0.75, "small_business": 0.25},
}
ADDITIVE_METRICS = ["revenue", "orders", "sessions"]
RATE_METRICS = {"conversion_rate": ("orders", "sessions"), "aov": ("revenue", "orders")}
METRICS = [*ADDITIVE_METRICS, *RATE_METRICS]
MECHANISMS = ["volume", "rate", "mix", "missing_data"]

N_WEEKS = 12
BASE_DAILY_SESSIONS = 20_000
ALPHA = 0.05
_DOW = np.array([1.0, 0.97, 0.97, 1.0, 1.05, 1.15, 1.1])
_SEG_CONV = {"consumer": 0.03, "small_business": 0.07}
_CHANNEL_CONV = {"web": 1.0, "app": 1.2, "marketplace": 0.8}
_CAT_AOV = {"electronics": 120.0, "home": 45.0, "apparel": 30.0, "beauty": 18.0}
_SEG_AOV = {"consumer": 1.0, "small_business": 1.5}
_PAST_EVENTS = ["Newsletter template refresh", "Help center migration", "Brand photo shoot"]
_FUTURE_EVENTS = ["Summer sale (planned)", "Back-to-school campaign (planned)"]


def _cells() -> pd.DataFrame:
    dims = list(DIMENSIONS)
    cells = pd.DataFrame(list(product(*(DIMENSIONS[d] for d in dims))), columns=dims)
    cells["weight"] = np.prod([cells[d].map(DIMENSIONS[d]) for d in dims], axis=0)
    cells["conv"] = cells.segment.map(_SEG_CONV) * cells.channel.map(_CHANNEL_CONV)
    cells["aov"] = cells.category.map(_CAT_AOV) * cells.segment.map(_SEG_AOV)
    return cells


CELLS = _cells()


@dataclass
class RootCause:
    dimension: str
    value: str
    direction: str
    mechanism: str
    metric: str
    equivalents: list[tuple[str, str, str]] = field(default_factory=list)

    def keys(self) -> set[tuple[str, str, str]]:
        own = (self.dimension, self.value, self.direction)
        return {tuple(x.lower() for x in k) for k in [own, *self.equivalents]}


@dataclass
class Truth:
    root_causes: list[RootCause]
    is_real_change: bool
    is_expected: bool = False
    is_data_issue: bool = False


@dataclass
class KnownEvent:
    name: str
    start: str
    end: str
    description: str
    category: str = "unknown"
    expected_metrics: tuple[str, ...] = ()
    expected_direction: str = "unknown"


@dataclass
class Scenario:
    id: str
    family: str
    metric: str
    frame: pd.DataFrame = field(repr=False)
    start: str
    baseline: tuple[str, str]
    current: tuple[str, str]
    events: list[KnownEvent]
    truth: Truth
    description: str

    def connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.register("daily", self.frame)
        return con


def _simulate(
    rng: np.random.Generator,
    days: pd.DatetimeIndex,
    sess_mult: np.ndarray,
    conv_mult: np.ndarray,
    drop: np.ndarray,
) -> pd.DataFrame:
    day_factor = _DOW[days.day_of_week.to_numpy()] * rng.lognormal(0, 0.04, len(days))
    lam = BASE_DAILY_SESSIONS * np.outer(day_factor, CELLS.weight.to_numpy()) * sess_mult
    sessions = rng.poisson(lam)
    p = np.clip(CELLS.conv.to_numpy()[None, :] * conv_mult, 0.0, 1.0)
    orders = rng.binomial(sessions, p)
    shape = 4.0
    revenue = rng.gamma(np.maximum(orders * shape, 1e-9), CELLS.aov.to_numpy()[None, :] / shape)
    revenue = np.where(orders > 0, revenue, 0.0)
    n_days, n_cells = sessions.shape
    frame = pd.DataFrame(
        {
            "date": np.repeat(days.to_numpy(), n_cells),
            **{d: np.tile(CELLS[d].to_numpy(), n_days) for d in DIMENSIONS},
            "sessions": sessions.ravel(),
            "orders": orders.ravel(),
            "revenue": np.round(revenue.ravel(), 2),
        }
    )
    return frame.loc[~drop.ravel()].reset_index(drop=True)


def _pick_slice(rng: np.random.Generator, dims: list[str]) -> tuple[str, str]:
    dim = str(rng.choice(dims))
    values = [v for v, share in DIMENSIONS[dim].items() if share >= 0.2]
    return dim, str(rng.choice(values))


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


def _plant(rng: np.random.Generator, family: str, index: int, seed: int) -> Scenario:
    start = pd.Timestamp("2026-01-05") + pd.Timedelta(weeks=int(rng.integers(0, 30)))
    days = pd.date_range(start, periods=N_WEEKS * 7, freq="D")
    n_days, n_cells = len(days), len(CELLS)
    cur = slice(n_days - 7, n_days)
    sess = np.ones((n_days, n_cells))
    conv = np.ones((n_days, n_cells))
    drop = np.zeros((n_days, n_cells), dtype=bool)
    cur_start, cur_end = days[n_days - 7], days[-1]
    past = cur_start - pd.Timedelta(weeks=int(rng.integers(3, 7)))
    events = [
        KnownEvent(
            str(rng.choice(_PAST_EVENTS)),
            _iso(past),
            _iso(past + pd.Timedelta(days=2)),
            "Internal change with no expected customer impact.",
            category="internal_change",
        ),
        KnownEvent(
            str(rng.choice(_FUTURE_EVENTS)),
            _iso(cur_end + pd.Timedelta(weeks=int(rng.integers(2, 5)))),
            _iso(cur_end + pd.Timedelta(weeks=5)),
            "Planned promotion.",
            category="planned_promotion",
        ),
    ]
    causes: list[RootCause] = []
    truth = Truth(causes, is_real_change=True)
    metric = "revenue"

    if family == "single_slice_drop":
        metric = str(rng.choice(["revenue", "orders"], p=[0.7, 0.3]))
        dim, value = _pick_slice(rng, ["region", "channel", "category"])
        factor = rng.uniform(0.35, 0.6)
        sess[cur, (CELLS[dim] == value).to_numpy()] *= factor
        causes.append(RootCause(dim, value, "down", "volume", metric))
        desc = f"{dim}={value} sessions x{factor:.2f}"
    elif family == "two_causes":
        dims = [str(d) for d in rng.choice(["region", "channel", "category"], 2, replace=False)]
        parts = []
        for dim in dims:
            _, value = _pick_slice(rng, [dim])
            factor = rng.uniform(0.4, 0.6)
            sess[cur, (CELLS[dim] == value).to_numpy()] *= factor
            causes.append(RootCause(dim, value, "down", "volume", metric))
            parts.append(f"{dim}={value} sessions x{factor:.2f}")
        desc = "; ".join(parts)
    elif family == "mix_shift":
        metric = "conversion_rate"
        grow = str(rng.choice(["consumer", "small_business"]))
        other = "small_business" if grow == "consumer" else "consumer"
        factor = rng.uniform(1.7, 2.2) if grow == "consumer" else rng.uniform(1.8, 2.4)
        sess[cur, (CELLS.segment == grow).to_numpy()] *= factor
        causes.append(RootCause("segment", grow, "up", "mix", metric, [("segment", other, "down")]))
        desc = f"segment={grow} sessions x{factor:.2f}; within-segment conversion unchanged"
    elif family == "rate_change":
        metric = "conversion_rate"
        dim, value = _pick_slice(rng, ["segment", "channel", "region"])
        up = rng.random() < 0.3
        factor = rng.uniform(1.3, 1.5) if up else rng.uniform(0.55, 0.7)
        conv[cur, (CELLS[dim] == value).to_numpy()] *= factor
        causes.append(RootCause(dim, value, "up" if up else "down", "rate", metric))
        desc = f"{dim}={value} conversion x{factor:.2f}; traffic mix unchanged"
    elif family == "expected_seasonality":
        up = rng.random() < 0.6
        factor = rng.uniform(1.35, 1.6) if up else rng.uniform(0.6, 0.72)
        sess[cur] *= factor
        name = "Seasonal sale" if up else "Public holiday week"
        events.append(
            KnownEvent(
                name,
                _iso(cur_start - pd.Timedelta(days=1)),
                _iso(cur_end),
                "Site-wide promotion; traffic expected well above normal."
                if up
                else "National holiday; traffic expected well below normal.",
                category="promotion" if up else "public_holiday",
                expected_metrics=("sessions", "orders", "revenue"),
                expected_direction="up" if up else "down",
            )
        )
        truth.is_expected = True
        desc = f"{name}: all sessions x{factor:.2f}"
    elif family == "noise_only":
        metric = str(rng.choice(["revenue", "orders", "conversion_rate", "aov"]))
        truth.is_real_change = False
        desc = "no planted change"
    elif family == "data_quality":
        dim, value = _pick_slice(rng, ["region", "channel"])
        k = int(rng.integers(2, 4))
        drop[n_days - k :, (CELLS[dim] == value).to_numpy()] = True
        causes.append(RootCause(dim, value, "down", "missing_data", metric))
        truth.is_real_change = False
        truth.is_data_issue = True
        desc = f"{dim}={value} rows missing for the last {k} days (failed load)"
    else:
        raise ValueError(f"Unknown family {family!r}")

    return Scenario(
        id=f"{family}-s{seed}-{index:03d}",
        family=family,
        metric=metric,
        frame=_simulate(rng, days, sess, conv, drop),
        start=_iso(days[0]),
        baseline=(_iso(days[n_days - 14]), _iso(days[n_days - 8])),
        current=(_iso(cur_start), _iso(cur_end)),
        events=events,
        truth=truth,
        description=desc,
    )


def make_scenario(index: int, seed: int = 0, family: str | None = None) -> Scenario:
    from dsal.rca.tools import significance

    family = family or FAMILIES[index % len(FAMILIES)]
    for attempt in range(100):
        sc = _plant(np.random.default_rng([seed, index, attempt]), family, index, seed)
        significant = significance(sc, sc.metric)["p_value"] < ALPHA
        if significant != (family == "noise_only"):
            return sc
    raise RuntimeError(f"Could not plant a consistent {family} scenario (seed={seed}, i={index})")


def build_scenarios(n: int = 40, seed: int = 0) -> list[Scenario]:
    return [make_scenario(i, seed) for i in range(n)]
