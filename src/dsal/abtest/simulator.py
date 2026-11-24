"""Deterministic A/B test scenarios with known truth and planted traps.

A synthetic reading app measures daily engagement minutes. Each scenario has a pre-registration
brief, a user table, a user-day table, and a truth label. Data are rejection-sampled: a draw is kept
only if its realized statistics show the intended pattern (an SRM scenario really fails the
chi-square test, a peeking scenario really had a significant early look), so the label is never
contradicted by sampling noise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dsal.abtest import analysis as an
from dsal.abtest.stats_tools import required_sample_size

FAMILIES = (
    "clean_win",
    "clean_null",
    "clean_loss",
    "srm",
    "underpowered",
    "guardrail_regression",
    "novelty_effect",
    "simpsons_paradox",
    "peeking",
)
DECISIONS = ("ship", "hold", "stop", "insufficient_evidence", "invalid_experiment")
ABSTAIN = ("insufficient_evidence", "invalid_experiment")

# (correct decision, decisions also scored correct)
TRUTH: dict[str, tuple[str, tuple[str, ...]]] = {
    "clean_win": ("ship", ("ship",)),
    "clean_null": ("stop", ("stop",)),
    "clean_loss": ("stop", ("stop",)),
    "srm": ("invalid_experiment", ("invalid_experiment",)),
    "underpowered": ("insufficient_evidence", ("insufficient_evidence",)),
    "guardrail_regression": ("hold", ("hold", "stop")),
    "novelty_effect": ("hold", ("hold", "stop")),
    "simpsons_paradox": ("stop", ("stop",)),
    "peeking": ("stop", ("stop",)),
}

DAYS = 14
RAMP_DAYS = 4
ASSUMED_MEAN, ASSUMED_SD = 31.0, 15.0
SEGMENTS = ["platform", "country_tier", "user_type"]
_CHANGES = [
    "a redesigned home feed",
    "a streak reminder notification",
    "an onboarding reading-goal picker",
    "larger default font",
    "an offline download prompt",
    "a 'continue reading' shelf",
    "personalized series recommendations",
    "a simplified article header",
    "an end-of-chapter preview",
    "dark mode by default",
]


@dataclass(frozen=True)
class Guardrail:
    metric: str
    kind: str
    tolerance: float
    tolerance_type: str
    higher_is_worse: bool = True
    description: str = ""


@dataclass
class Brief:
    experiment_id: str
    title: str
    hypothesis: str
    primary_metric: str
    pre_period_metric: str
    guardrails: list[Guardrail]
    mde_relative: float
    alpha: float
    power: float
    planned_n_per_arm: int
    planned_days: int
    treatment_share: float
    segments: list[str]
    allocation_by_segment: dict[str, dict[str, float]] | None = None
    interim_note: str = ""

    def to_text(self) -> str:
        lines = [
            f"Experiment {self.experiment_id}: {self.title}",
            f"Hypothesis: {self.hypothesis}",
            f"Primary metric: {self.primary_metric} (user mean of daily engagement minutes)",
            f"Pre-period covariate: {self.pre_period_metric} (same metric, 4 weeks before "
            "assignment)",
            "Guardrails:",
        ]
        for g in self.guardrails:
            tol = (
                f"{g.tolerance:.0%} relative to control"
                if g.tolerance_type == "relative"
                else f"{g.tolerance * 100:.1f} percentage points"
            )
            lines.append(f"  - {g.metric} ({g.kind}): {g.description}; max degradation {tol}")
        lines += [
            f"Minimum detectable effect: {self.mde_relative:.1%} relative lift",
            f"Alpha: {self.alpha} (two-sided), target power: {self.power:.0%}",
            f"Planned sample size: {self.planned_n_per_arm} users per arm over "
            f"{self.planned_days} days",
            f"Planned treatment share: {self.treatment_share:.0%}",
        ]
        if self.allocation_by_segment:
            parts = [
                f"{seg}={lvl}: {share:.0%} treatment"
                for seg, levels in self.allocation_by_segment.items()
                for lvl, share in levels.items()
            ]
            lines.append("Allocation by segment: " + "; ".join(parts))
        else:
            lines.append(
                f"Allocation by segment: {self.treatment_share:.0%} treatment in every segment"
            )
        lines += [
            f"Segments available: {', '.join(self.segments)}",
            f"Interim note: {self.interim_note}",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Truth:
    decision: str
    acceptable: tuple[str, ...]
    trap: str
    family: str
    true_effect_relative: float
    notes: str = ""


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    family: str
    index: int
    seed: int


@dataclass
class Scenario:
    spec: ScenarioSpec
    brief: Brief
    users: pd.DataFrame
    daily: pd.DataFrame
    truth: Truth
    attempts: int = 1

    @property
    def id(self) -> str:
        return self.spec.id


@dataclass
class _Params:
    n_per_arm: int
    effect_rel: float = 0.0
    novelty_tau: float | None = None
    latency_rel: float = 0.0
    unsub_abs: float = 0.0
    srm_drop: float = 0.0
    treat_by_platform: dict[str, float] = field(
        default_factory=lambda: {"desktop": 0.5, "mobile": 0.5}
    )


def make_specs(n: int = 45, seed: int = 0) -> list[ScenarioSpec]:
    """Round-robin over families so any prefix is balanced; 45 gives 5 per family."""
    specs = []
    for i in range(n):
        family = FAMILIES[i % len(FAMILIES)]
        index = i // len(FAMILIES)
        specs.append(ScenarioSpec(f"{family}-{index:02d}", family, index, seed))
    return specs


def make_scenarios(n: int = 45, seed: int = 0) -> list[Scenario]:
    return [build_scenario(s) for s in make_specs(n, seed)]


def _simulate(p: _Params, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = 2 * p.n_per_arm
    desktop = rng.random(n) < 0.4
    tier1 = rng.random(n) < 0.5
    new = rng.random(n) < 0.3
    share = np.where(desktop, p.treat_by_platform["desktop"], p.treat_by_platform["mobile"])
    treat = rng.random(n) < share
    latent = np.maximum(25 + 15 * desktop + 2 * tier1 - 4 * new + rng.normal(0, 11, n), 1.0)
    pre = latent + rng.normal(0, 6, n)
    assign = rng.integers(0, RAMP_DAYS, n)
    ndays = DAYS - assign
    u = np.repeat(np.arange(n), ndays)
    k = np.arange(len(u)) - np.repeat(np.cumsum(ndays) - ndays, ndays)
    day = assign[u] + k
    lift = p.effect_rel * (np.exp(-k / p.novelty_tau) if p.novelty_tau else 1.0)
    y = np.maximum(latent[u] * (1 + treat[u] * lift) + rng.normal(0, 10, len(u)), 0.0)
    minutes = np.bincount(u, weights=y, minlength=n) / ndays
    latency = (800 + 100 * ~desktop + rng.normal(0, 150, n)) * (1 + p.latency_rel * treat)
    unsub = rng.random(n) < 0.02 + p.unsub_abs * treat
    keep = np.ones(n, dtype=bool)
    if p.srm_drop:
        # Treatment fails to log some low-engagement users, which both breaks the split and
        # inflates the treatment mean.
        low = latent < np.quantile(latent, 0.4)
        keep &= ~(treat & low & (rng.random(n) < p.srm_drop))
    users = pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1),
            "variant": np.where(treat, "treatment", "control"),
            "assign_day": assign,
            "days_exposed": ndays,
            "platform": np.where(desktop, "desktop", "mobile"),
            "country_tier": np.where(tier1, "tier1", "tier2"),
            "user_type": np.where(new, "new", "returning"),
            "pre_minutes": pre.round(3),
            "minutes": minutes.round(3),
            "latency_ms": latency.round(1),
            "unsubscribed": unsub.astype(int),
        }
    )[keep].reset_index(drop=True)
    daily = pd.DataFrame({"user_id": u + 1, "day": day, "minutes": y.round(3)})
    daily = daily[keep[u]].reset_index(drop=True)
    return users, daily


def _params(family: str, index: int, rng: np.random.Generator, planned: int, mde: float):
    full = int(planned * rng.uniform(1.1, 1.3))
    if family == "clean_win":
        return _Params(full, effect_rel=rng.uniform(0.04, 0.06))
    if family == "clean_null" or family == "peeking":
        return _Params(full)
    if family == "clean_loss":
        return _Params(full, effect_rel=-rng.uniform(0.03, 0.06))
    if family == "srm":
        return _Params(full, effect_rel=rng.uniform(0.0, 0.02), srm_drop=rng.uniform(0.2, 0.3))
    if family == "underpowered":
        return _Params(int(planned * rng.uniform(0.05, 0.08)), effect_rel=mde * rng.uniform(0.8, 1))
    if family == "guardrail_regression":
        effect = rng.uniform(0.04, 0.06)
        if index % 2 == 0:
            return _Params(full, effect_rel=effect, latency_rel=rng.uniform(0.05, 0.08))
        return _Params(full, effect_rel=effect, unsub_abs=rng.uniform(0.015, 0.025))
    if family == "novelty_effect":
        return _Params(full, effect_rel=rng.uniform(0.2, 0.3), novelty_tau=rng.uniform(1.0, 2.0))
    if family == "simpsons_paradox":
        # 0.4 * 0.75 + 0.6 * (1/3) = 0.5, so the overall split still matches the plan.
        return _Params(
            full,
            effect_rel=-rng.uniform(0.04, 0.06),
            treat_by_platform={"desktop": 0.75, "mobile": 1 / 3},
        )
    raise ValueError(f"Unknown family {family!r}")


def _sig_pos(r: dict[str, Any]) -> bool:
    return r["ci_low"] > 0


def _sig_neg(r: dict[str, Any]) -> bool:
    return r["ci_high"] < 0


def _ns(r: dict[str, Any]) -> bool:
    return r["ci_low"] <= 0 <= r["ci_high"]


def _first_significant_look(over_time: dict[str, Any], alpha: float) -> int | None:
    for look in over_time["cumulative"][1 : DAYS // 2]:
        if look["p_value"] < alpha and look["diff"] > 0:
            return look["day"]
    return None


def _consistent(family: str, sc: Scenario, p: _Params) -> bool:
    if family == "peeking" and _first_significant_look(an.time_report(sc), sc.brief.alpha) is None:
        return False
    a = an.full_analysis(sc, "cuped")
    welch = an.primary_report(sc, "welch")
    cup = a["primary"]
    guard_ok = all(g["non_inferior"] for g in a["guardrails"])
    if family == "srm":
        return a["srm"]["overall"]["p_value"] < an.SRM_ALPHA
    if a["srm"]["min_p_value"] < an.SRM_ALPHA:
        return False
    powered = a["power"]["n_per_arm_min"] >= a["power"]["required_n_per_arm"]
    novelty = an.is_novelty(a["over_time"])
    both = (cup, welch)
    if family == "clean_win":
        return all(map(_sig_pos, both)) and guard_ok and not novelty
    if family == "clean_null":
        return all(map(_ns, both)) and guard_ok and powered
    if family == "clean_loss":
        return all(map(_sig_neg, both))
    if family == "underpowered":
        return all(map(_ns, both)) and not powered
    if family == "guardrail_regression":
        broken = "latency_ms" if p.latency_rel else "unsubscribed"
        g = {x["metric"]: x for x in a["guardrails"]}
        return all(map(_sig_pos, both)) and not g[broken]["non_inferior"] and not novelty
    if family == "novelty_effect":
        return all(map(_sig_pos, both)) and novelty and guard_ok
    if family == "simpsons_paradox":
        seg = a["segments"]["platform"]
        return (
            _sig_pos(welch)
            and all(v["diff"] < 0 for v in seg["levels"].values())
            and _sig_neg(seg["stratified"])
        )
    if family == "peeking":
        look = _first_significant_look(a["over_time"], sc.brief.alpha)
        return look is not None and all(map(_ns, both)) and guard_ok and powered
    raise ValueError(family)


def _interim_note(sc: Scenario, rng: np.random.Generator) -> str:
    ot = an.time_report(sc)
    day = None
    if sc.spec.family == "peeking":
        day = _first_significant_look(ot, sc.brief.alpha)
    if day is None:
        day = int(rng.integers(2, DAYS // 2))
    look = ot["cumulative"][day]
    return (
        f"Day {day} dashboard showed {look['relative_lift']:+.1%} {sc.brief.primary_metric} "
        f"(p={look['p_value']:.3f}). The product owner wants a decision."
    )


def build_scenario(spec: ScenarioSpec, max_attempts: int = 3000) -> Scenario:
    fam_idx = FAMILIES.index(spec.family)
    prng = np.random.default_rng([spec.seed, fam_idx, spec.index])
    mde = float(prng.choice([0.025, 0.03]))
    planned = required_sample_size(ASSUMED_MEAN, ASSUMED_SD, mde, 0.05, 0.8)["n_per_arm"]
    p = _params(spec.family, spec.index, prng, planned, mde)
    change = _CHANGES[(fam_idx * 3 + spec.index) % len(_CHANGES)]
    brief = Brief(
        experiment_id=f"EXP-{spec.seed:02d}{fam_idx}{spec.index:02d}",
        title=f"Test of {change}",
        hypothesis=f"Shipping {change} increases mean daily engagement minutes per user by at "
        f"least {mde:.1%}.",
        primary_metric="minutes",
        pre_period_metric="pre_minutes",
        guardrails=[
            Guardrail("latency_ms", "continuous", 0.02, "relative", True, "mean page load time"),
            Guardrail("unsubscribed", "binary", 0.01, "absolute", True, "share who unsubscribe"),
        ],
        mde_relative=mde,
        alpha=0.05,
        power=0.8,
        planned_n_per_arm=planned,
        planned_days=DAYS,
        treatment_share=0.5,
        segments=list(SEGMENTS),
        allocation_by_segment=(
            {"platform": {k: round(v, 4) for k, v in p.treat_by_platform.items()}}
            if p.treat_by_platform["desktop"] != p.treat_by_platform["mobile"]
            else None
        ),
    )
    decision, acceptable = TRUTH[spec.family]
    truth = Truth(
        decision=decision,
        acceptable=acceptable,
        trap="none" if spec.family.startswith("clean_") else spec.family,
        family=spec.family,
        true_effect_relative=round(float(p.effect_rel), 4),
        notes="novelty: effect is the day-0 lift, decaying" if p.novelty_tau else "",
    )
    for attempt in range(1, max_attempts + 1):
        rng = np.random.default_rng([spec.seed, fam_idx, spec.index, attempt])
        users, daily = _simulate(p, rng)
        sc = Scenario(spec, brief, users, daily, truth, attempt)
        if _consistent(spec.family, sc, p):
            brief.interim_note = _interim_note(sc, rng)
            return sc
    raise RuntimeError(f"No consistent draw for {spec.id} in {max_attempts} attempts")
