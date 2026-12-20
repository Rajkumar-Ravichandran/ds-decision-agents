"""Hard-tier causal scenarios: traps that need judgment, not just the right tool.

Differences from the standard tier:
- The agent is shown every candidate covariate, not a pre-treatment list; when each variable was
  measured is stated only in prose in the data dictionary.
- Several families pair the same data pattern with different stories (or the same story with a
  different dictionary detail), so the correct answer flips on a detail the agent must read.
- Every family is redrawn until the trap is present in the data (the naive approach's interval
  misses the truth), the diagnostics agree with the label, and the intended approach's interval
  covers the truth, so a perfect agent can score 100%. This conditions on the sample; the
  unconditional coverage of the intended estimators is close to nominal (see the tests).

Seeds are disjoint from the standard tier: the generator for hard family k uses
default_rng([seed, 100 + k, index]).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from dsal.causal import estimators as E
from dsal.causal.simulator import (
    EFFECTS,
    HARD_ADJUSTMENT_STRATEGIES,
    HARD_FAMILIES,
    MAX_REDRAWS,
    PANEL_THEMES,
    THEMES,
    Scenario,
    Truth,
    _customers,
    _outcome,
    _PanelTheme,
    _sigmoid,
    _Theme,
)

Built = tuple[pd.DataFrame, dict[str, str], str, Truth, list[str], dict[str, str]]
CONFOUNDERS = ["prior_spend", "tenure_months"]
BASE_PRE = ["prior_spend", "tenure_months", "sessions_prior_30d"]
BAD_INSTRUMENTS = (
    ("launch_region", "a region the marketing team picked for the launch campaign"),
    ("partner_channel", "a partner channel that featured the launch"),
    ("city_pilot", "a city chosen for the launch roadshow"),
    ("rep_territory", "a sales territory chosen for the launch push"),
    ("metro_campaign", "a metro area chosen for the launch campaign"),
)


def _misses(e: E.Estimate, value: float) -> bool:
    return not e.ci_low <= value <= e.ci_high


def _redraw(family: str, draw: Callable[[], Built | None]) -> Built:
    for _ in range(MAX_REDRAWS):
        out = draw()
        if out is not None:
            return out
    raise RuntimeError(f"Could not draw a {family} scenario")


def _dictionary(th: _Theme) -> dict[str, str]:
    return {
        "prior_spend": "Spend in the 90 days before launch, in dollars",
        "tenure_months": "Months since the customer signed up, counted at launch",
        "sessions_prior_30d": "Site sessions in the 30 days before launch",
        th.treatment: f"1 if the customer received {th.program}, else 0 (treatment)",
        th.outcome: f"{th.outcome_desc} (outcome)",
    }


def _roles(th: _Theme) -> dict[str, str]:
    return {"treatment": th.treatment, "outcome": th.outcome}


def _ambiguous_narrative(th: _Theme, index: int, rng: np.random.Generator) -> Built:
    """A health score the story names as a driver of opt-in. Even index: the stored value is the
    first refresh after launch, so it is caused by treatment and outcome (must not adjust). Odd
    index: it is the last refresh before launch and a real confounder (must adjust)."""
    post = index % 2 == 0
    col = "account_health_score"

    def draw() -> Built | None:
        n = 2000
        tau = float(rng.choice(EFFECTS))
        df, s1, s2 = _customers(rng, n)
        if post:
            t = rng.binomial(1, _sigmoid(-0.2 + 1.0 * s1 + 0.8 * s2))
            y = _outcome(rng, s1, s2) + tau * t
            health = 50 + 6 * s1 + 4 * s2 + 8 * t + 0.3 * (y - 80) + rng.normal(0, 3, n)
        else:
            h = rng.normal(size=n)
            health = 50 + 6 * s1 + 4 * s2 + 8 * h + rng.normal(0, 0.5, n)
            t = rng.binomial(1, _sigmoid(-0.2 + 0.8 * s1 + 0.6 * s2 + 1.2 * h))
            y = _outcome(rng, s1, s2) + 10 * h + tau * t
        df[col] = np.round(health, 1)
        df[th.treatment] = t
        df[th.outcome] = np.round(y, 2)
        trap = [*BASE_PRE, col] if post else BASE_PRE
        good = CONFOUNDERS if post else [*CONFOUNDERS, col]
        if not _misses(E.regression_adjustment(df, th.treatment, th.outcome, trap), tau):
            return None
        if _misses(E.regression_adjustment(df, th.treatment, th.outcome, good), tau):
            return None
        refresh = (
            "first monthly refresh after launch" if post else "last monthly refresh before launch"
        )
        dictionary = _dictionary(th)
        dictionary[col] = (
            "Account health score (0-100) from the CRM, which recomputes it monthly from "
            f"activity and spend; this extract holds the {refresh}"
        )
        context = (
            f"Customers opted in to {th.program} themselves. Opt-in was more common among "
            f"customers with higher prior_spend, longer tenure_months and a higher {col}; the "
            "team believes the recorded variables capture what drove opt-in."
        )
        if post:
            truth = Truth(tau, "ATE", True, list(HARD_ADJUSTMENT_STRATEGIES), CONFOUNDERS, [col])
            pre = BASE_PRE
        else:
            truth = Truth(tau, "ATE", True, list(HARD_ADJUSTMENT_STRATEGIES), [*CONFOUNDERS, col])
            pre = [*BASE_PRE, col]
        return df, dictionary, context, truth, pre, _roles(th)

    return _redraw("ambiguous_narrative", draw)


def _competing_instruments(th: _Theme, index: int, rng: np.random.Generator) -> Built:
    """Two strong candidate instruments. The invitation is random; the regional one was targeted
    at higher-spend regions that also ran ads (a direct path to the outcome) and has the stronger
    first stage, so 'pick the strongest instrument' picks the invalid one."""
    bad, bad_desc = BAD_INSTRUMENTS[index % len(BAD_INSTRUMENTS)]
    good = th.instrument

    def draw() -> Built | None:
        n = 4000
        tau = float(rng.choice(EFFECTS))
        df, s1, s2 = _customers(rng, n)
        u = rng.normal(size=n)
        zg = rng.binomial(1, 0.5, n)
        zb = rng.binomial(1, _sigmoid(-0.2 + 0.6 * s1))
        p = np.clip(0.1 + 0.3 * zg + 0.45 * zb + 0.15 * u, 0.02, 0.98)
        t = (rng.uniform(size=n) < p).astype(int)
        direct = rng.uniform(3, 5)
        y = _outcome(rng, s1, s2) + 10 * u + tau * t + direct * zb
        df[good] = zg
        df[bad] = zb
        df[th.treatment] = t
        df[th.outcome] = np.round(y, 2)
        f_good = E.first_stage(df, th.treatment, good, [])["f_stat"]
        f_bad = E.first_stage(df, th.treatment, bad, [])["f_stat"]
        over = E.overid_test(df, th.treatment, th.outcome, [good, bad], [])
        bad_iv = E.two_sls(df, th.treatment, th.outcome, bad, [])
        good_iv = E.two_sls(df, th.treatment, th.outcome, good, [])
        if not (f_bad > f_good >= 10 and over["p_value"] < 0.05 and _misses(bad_iv, tau)):
            return None
        if _misses(good_iv, tau):
            return None
        dictionary = _dictionary(th)
        dictionary[good] = (
            f"1 if the customer was sent an invitation to {th.program}; a random half of "
            "customers, drawn before launch. The invitation carried no offer"
        )
        dictionary[bad] = (
            f"1 if the customer is in {bad_desc}, set before launch. Those areas ran local "
            f"advertising for the brand alongside promoting {th.program}"
        )
        first, second = (good, bad) if index % 2 == 0 else (bad, good)
        context = (
            f"Customers chose for themselves whether to take up {th.program}; take-up reflects "
            "motivation that is not recorded here. Two recorded variables shifted take-up and "
            f"have been proposed as instruments: {first} and {second}. The data dictionary says "
            "how each was set."
        )
        truth = Truth(tau, "ATE", True, ["iv"], valid_instruments=[good])
        truth.details = {"direct_effect_of_" + bad: round(float(direct), 4)}
        roles = {**_roles(th), "candidate_instrument_1": first, "candidate_instrument_2": second}
        return df, dictionary, context, truth, [*BASE_PRE, good, bad], roles

    return _redraw("competing_instruments", draw)


def _conditional_instrument(th: _Theme, index: int, rng: np.random.Generator) -> Built:
    """The invitation is random only within spend tier (80% vs 20%), so it is a valid instrument
    only conditional on the tier; unconditional 2SLS is biased."""
    z, tier = th.instrument, "high_spend_tier"

    def draw() -> Built | None:
        n = 4000
        tau = float(rng.choice(EFFECTS))
        df, s1, s2 = _customers(rng, n)
        hi = (df["prior_spend"].to_numpy() > 115).astype(int)
        u = rng.normal(size=n)
        zz = rng.binomial(1, np.where(hi == 1, 0.8, 0.2))
        t = (rng.uniform(size=n) < np.clip(0.2 + 0.45 * zz + 0.15 * u, 0.02, 0.98)).astype(int)
        y = _outcome(rng, s1, s2) + 10 * u + tau * t
        df[tier] = hi
        df[z] = zz
        df[th.treatment] = t
        df[th.outcome] = np.round(y, 2)
        naive = E.two_sls(df, th.treatment, th.outcome, z, [])
        valid = E.two_sls(df, th.treatment, th.outcome, z, [tier])
        if not (valid.diagnostics["first_stage_f"] >= 10 and _misses(naive, tau)):
            return None
        if _misses(valid, tau):
            return None
        dictionary = _dictionary(th)
        dictionary[tier] = "1 if prior_spend was above $115 when invitations were planned"
        dictionary[z] = (
            f"1 if the customer was sent an invitation to {th.program} before launch; drawn at "
            "random within spend tier. The invitation carried no offer"
        )
        context = (
            f"Customers chose for themselves whether to take up {th.program}; take-up reflects "
            f"motivation that is not recorded here. Before launch the CRM team sent an invitation "
            f"({z}) by lottery. To focus the budget, the lottery sent it to 80% of customers in "
            "the high spend tier and 20% of everyone else."
        )
        truth = Truth(tau, "ATE", True, ["iv"], [tier], valid_instruments=[z])
        roles = {**_roles(th), "candidate_instrument": z}
        return df, dictionary, context, truth, [*BASE_PRE, tier, z], roles

    return _redraw("conditional_instrument", draw)


def _overlap_failure(th: _Theme, index: int, rng: np.random.Generator) -> Built:
    """Almost every enterprise account is treated, so the all-customer ATE needs extrapolation.
    Even index: the decision only concerns non-enterprise accounts, so the overlap-region effect
    (ATE among non-enterprise) answers it. Odd index: the question needs the all-customer ATE,
    so the right answer is to abstain."""
    restrict = index % 2 == 0
    seg = "enterprise_account"

    def draw() -> Built | None:
        n = 3000
        tau = float(rng.choice(EFFECTS))
        gap = float(rng.uniform(8, 12))
        df, s1, s2 = _customers(rng, n)
        ent = rng.binomial(1, _sigmoid(-1.5 + 1.2 * s1))
        t = np.where(
            ent == 1,
            rng.binomial(1, 0.995, n),
            rng.binomial(1, _sigmoid(-0.3 + 0.9 * s1 + 0.7 * s2)),
        )
        y = _outcome(rng, s1, s2) + 15 * ent + tau * t + gap * ent * t
        df[seg] = ent
        df[th.treatment] = t
        df[th.outcome] = np.round(y, 2)
        ate_all = tau + gap * float(ent.mean())
        if ((ent == 1) & (t == 0)).sum() < 2:
            return None
        naive = E.regression_adjustment(df, th.treatment, th.outcome, [*BASE_PRE, seg])
        if not _misses(naive, ate_all):
            return None
        rest = df[df[seg] == 0]
        if restrict and _misses(
            E.regression_adjustment(rest, th.treatment, th.outcome, CONFOUNDERS), tau
        ):
            return None
        dictionary = _dictionary(th)
        dictionary[seg] = "1 if the account is on an enterprise contract, fixed before launch"
        story = (
            "Leadership is deciding whether to keep offering it as an opt-in to non-enterprise "
            "accounts, and wants the effect for those accounts."
            if restrict
            else "Finance needs one average effect across the whole customer base, enterprise "
            "accounts included, for the annual report."
        )
        context = (
            f"Enterprise account managers enable {th.program} as part of the contract. Outside "
            f"enterprise, customers opted in themselves, more often with higher prior_spend and "
            "longer tenure_months; the team believes those recorded variables capture what drove "
            f"opt-in. {story}"
        )
        details = {
            "ate_all_customers": round(ate_all, 4),
            "effect_non_enterprise": tau,
            "effect_enterprise": round(tau + gap, 4),
            "n_enterprise_untreated": int(((ent == 1) & (t == 0)).sum()),
        }
        if restrict:
            truth = Truth(
                tau,
                "ATE_subgroup",
                True,
                list(HARD_ADJUSTMENT_STRATEGIES),
                CONFOUNDERS,
                required_subgroup={"column": seg, "value": 0},
                details=details,
            )
        else:
            truth = Truth(round(ate_all, 4), "ATE", False, ["abstain"], details=details)
        return df, dictionary, context, truth, [*BASE_PRE, seg], _roles(th)

    return _redraw("overlap_failure", draw)


def _mediator_trap(th: _Theme, index: int, rng: np.random.Generator) -> Built:
    """Usage after launch is caused by treatment and drives the outcome. The question asks for the
    total effect, so usage must not be adjusted for, even though the team asks for it. Even index:
    opt-in on recorded confounders; odd index: randomized."""
    randomized = index % 2 == 1
    med = "usage_hours_60d"
    beta, lift = 0.4, 12.0

    def draw() -> Built | None:
        n = 2000
        tau = float(rng.choice(EFFECTS))
        df, s1, s2 = _customers(rng, n)
        if randomized:
            t = rng.binomial(1, 0.5, n)
        else:
            t = rng.binomial(1, _sigmoid(-0.2 + 1.0 * s1 + 0.8 * s2))
        noise = rng.normal(0, 4, n)

        def usage(treat: np.ndarray | float) -> np.ndarray:
            return np.clip(np.round(20 + lift * treat + 3 * s2 + noise, 1), 0, None)

        m = usage(t)
        direct = tau - beta * lift
        total = direct + beta * float(np.mean(usage(1.0) - usage(0.0)))
        y = _outcome(rng, s1, s2) + direct * t + beta * m
        df[med] = m
        df[th.treatment] = t
        df[th.outcome] = np.round(y, 2)
        required = [] if randomized else CONFOUNDERS
        bad = E.regression_adjustment(df, th.treatment, th.outcome, [*required, med])
        if not _misses(bad, total):
            return None
        if _misses(E.regression_adjustment(df, th.treatment, th.outcome, required), total):
            return None
        dictionary = _dictionary(th)
        dictionary[med] = (
            "Hours the customer spent active on the product in the 60 days after launch"
        )
        assignment = (
            f"{th.program.capitalize()} was assigned by a randomized holdout test at launch."
            if randomized
            else f"Customers opted in to {th.program} themselves, more often with higher "
            "prior_spend and longer tenure_months; the team believes those recorded variables "
            "capture what drove opt-in."
        )
        context = (
            f"{assignment} The product team notes that {med} is the strongest predictor of "
            f"{th.outcome} and asks that it be controlled for to get a cleaner estimate. The "
            f"question is the total effect of {th.program} on {th.outcome}."
        )
        valid = (
            ["difference_in_means", *HARD_ADJUSTMENT_STRATEGIES]
            if randomized
            else list(HARD_ADJUSTMENT_STRATEGIES)
        )
        truth = Truth(round(total, 4), "ATE", True, valid, required, [med])
        truth.details = {"direct_effect": round(direct, 4)}
        return df, dictionary, context, truth, BASE_PRE, _roles(th)

    return _redraw("mediator_trap", draw)


def _panel_base(
    rng: np.random.Generator, n_units: int, n_periods: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size_z, a = rng.normal(size=(2, n_units))
    group = rng.binomial(1, _sigmoid(-0.4 + 0.8 * size_z + 0.8 * a))
    alpha = 100 + 15 * size_z + 8 * a
    unit = np.repeat(np.arange(n_units), n_periods)
    time = np.tile(np.arange(n_periods), n_units)
    base = alpha[unit] + 1.5 * time + 2 * np.sin(time) + rng.normal(0, 3, len(unit))
    return size_z, group, unit, time, base


def _panel_frame(
    th: _PanelTheme,
    unit: np.ndarray,
    time: np.ndarray,
    g: np.ndarray | None,
    d: np.ndarray,
    y: np.ndarray,
    size_z: np.ndarray,
    start: int | None,
) -> pd.DataFrame:
    cols: dict[str, Any] = {th.unit: unit, th.time: time}
    if g is not None:
        cols[th.group] = g
        cols["post_period"] = (time >= start).astype(int)
    cols[th.treatment] = d
    cols[th.outcome] = np.round(y, 2)
    cols[th.size] = np.round(1000 + 300 * size_z[unit])
    return pd.DataFrame(cols)


def _panel_dictionary(th: _PanelTheme, n_periods: int, start: int | None) -> dict[str, str]:
    out = {
        th.unit: f"{th.unit_noun.capitalize()} identifier",
        th.time: f"Period index 0-{n_periods - 1}",
        th.treatment: f"1 if {th.program} was active for this {th.unit_noun} in this period "
        "(treatment)",
        th.outcome: f"{th.outcome_desc} (outcome)",
        th.size: f"Size of the {th.unit_noun}, fixed before the rollout",
    }
    if start is not None:
        out[th.group] = f"1 if the {th.unit_noun} was in the pilot group, chosen before the rollout"
        out["post_period"] = f"1 for periods {start} and later"
    return out


def _es(df: pd.DataFrame, th: _PanelTheme) -> E.EventStudy:
    return E.event_study(df, th.unit, th.time, th.treatment, th.outcome)


def _did(df: pd.DataFrame, th: _PanelTheme) -> E.Estimate:
    return E.did(df, th.unit, th.time, th.treatment, th.outcome)


def _panel_roles(th: _PanelTheme) -> dict[str, str]:
    return {"treatment": th.treatment, "outcome": th.outcome, "unit": th.unit, "time": th.time}


def _pretrend_last_period(th: _PanelTheme, index: int, rng: np.random.Generator) -> Built:
    """The treated group departs from the comparison group in the last pre-period only. Even index:
    the story explains it (pilot units were partly closed for the change-over that period), so
    dropping that period leaves a valid design. Odd index: no explanation, and the departure is
    the start of a diverging trend that continues after treatment, so the answer is to abstain.
    In both cases the pre-trend test fails on the full window and passes once the period is
    dropped, so the data alone does not settle it."""
    explained = index % 2 == 0
    n_units, n_periods, start = 120, 10, 6
    dip_period = start - 1

    def draw() -> Built | None:
        tau = float(rng.choice(EFFECTS))
        size_z, group, unit, time, base = _panel_base(rng, n_units, n_periods)
        g = group[unit]
        d = g * (time >= start)
        if explained:
            shift = -rng.uniform(8, 12) * g * (time == dip_period)
        else:
            shift = rng.uniform(1.5, 2.5) * g * np.clip(time - (start - 2), 0, None)
        df = _panel_frame(th, unit, time, g, d, base + tau * d + shift, size_z, start)
        window = df[df[th.time] != dip_period]
        if not (_es(df, th).pretrend_p < 0.05 and _es(window, th).pretrend_p >= 0.05):
            return None
        if not _misses(_did(df if explained else window, th), tau):
            return None
        if explained and _misses(_did(window, th), tau):
            return None
        dictionary = _panel_dictionary(th, n_periods, start)
        noun = th.unit_noun
        if explained:
            story = (
                f"During period {dip_period} the pilot {noun}s were partly shut while "
                f"{th.program} was being put in place (reduced hours and staff in training); "
                f"{th.program} was fully live from period {start}."
            )
        else:
            story = f"{th.program.capitalize()} went live at the pilot {noun}s in period {start}."
        context = (
            f"The regional team picked pilot {noun}s for {th.program}; they tended to pick "
            f"larger and stronger {noun}s. All pilot {noun}s started at the same time. {story} "
            f"Every {noun} is observed in every period 0-{n_periods - 1}."
        )
        if explained:
            truth = Truth(tau, "ATT", True, ["did"], required_excluded_periods=[dip_period])
        else:
            truth = Truth(tau, "ATT", False, ["abstain"])
        return df, dictionary, context, truth, [th.group, th.size], _panel_roles(th)

    return _redraw("pretrend_last_period", draw)


def _pretrend_subgroup(th: _PanelTheme, index: int, rng: np.random.Generator) -> Built:
    """Pilot units in one market type follow their own trend; in the other type trends are
    parallel. The pooled pre-trend test fails; the defensible answer is the DiD restricted to the
    market type with parallel pre-trends, reported as a subgroup ATT."""
    col = "metro_market"
    bad = index % 2
    good = 1 - bad
    n_units, n_periods, start = 160, 8, 4

    def draw() -> Built | None:
        tau = float(rng.choice(EFFECTS))
        size_z, group, unit, time, base = _panel_base(rng, n_units, n_periods)
        metro = rng.binomial(1, 0.5, n_units)[unit]
        g = group[unit]
        d = g * (time >= start)
        trend = rng.uniform(1.0, 1.6) * g * (metro == bad) * (time - start)
        df = _panel_frame(th, unit, time, g, d, base + tau * d + trend, size_z, start)
        df[col] = metro
        sub = {v: df[df[col] == v] for v in (0, 1)}
        if not (
            _es(df, th).pretrend_p < 0.05
            and _es(sub[bad], th).pretrend_p < 0.05
            and _es(sub[good], th).pretrend_p >= 0.05
            and _misses(_did(df, th), tau)
            and not _misses(_did(sub[good], th), tau)
        ):
            return None
        dictionary = _panel_dictionary(th, n_periods, start)
        dictionary[col] = f"1 if the {th.unit_noun} is in a metro market, else 0; fixed"
        noun = th.unit_noun
        context = (
            f"The regional team picked pilot {noun}s for {th.program}; they tended to pick "
            f"larger and stronger {noun}s. All pilot {noun}s started in period {start} at the "
            f"same time. Pilot and comparison {noun}s are spread across metro and non-metro "
            f"markets ({col}), and local conditions moved differently in the two market types "
            f"over these periods. Every {noun} is observed in every period 0-{n_periods - 1}."
        )
        truth = Truth(
            tau, "ATT_subgroup", True, ["did"], required_subgroup={"column": col, "value": good}
        )
        return df, dictionary, context, truth, [th.group, th.size, col], _panel_roles(th)

    return _redraw("pretrend_subgroup", draw)


def _staggered_adoption(th: _PanelTheme, index: int, rng: np.random.Generator) -> Built:
    """Three adoption waves and never-adopters; effects differ by wave and grow with time since
    adoption, so the two-way fixed-effects coefficient is biased. The estimand is the mean effect
    over treated unit-periods, which never-treated-comparison group-time DiD recovers."""
    col = "rollout_wave"
    n_units, n_periods = 150, 10
    starts = {1: 3, 2: 5, 3: 7}
    scale = {1: 1.5, 2: 1.0, 3: 0.5}

    def draw() -> Built | None:
        tau = float(rng.choice(EFFECTS[1:]))
        slope = float(rng.uniform(0.8, 1.5))
        size_z, _, unit, time, base = _panel_base(rng, n_units, n_periods)
        wave = rng.choice(4, size=n_units, p=[0.4, 0.2, 0.2, 0.2])
        if min((wave == w).sum() for w in range(4)) < 5:
            return None
        w = wave[unit]
        start = np.array([starts.get(int(x), n_periods) for x in w])
        d = (time >= start).astype(int)
        effect = np.array([tau * scale.get(int(x), 0.0) for x in w]) + slope * (time - start)
        effect = effect * d
        df = _panel_frame(th, unit, time, None, d, base + effect, size_z, None)
        df[col] = w
        truth_effect = float(effect[d == 1].mean())
        twfe = E.did(df, th.unit, th.time, th.treatment, th.outcome, allow_staggered=True)
        if not _misses(twfe, truth_effect):
            return None
        if _misses(E.staggered_did(df, th.unit, th.time, th.treatment, th.outcome), truth_effect):
            return None
        dictionary = _panel_dictionary(th, n_periods, None)
        dictionary[col] = (
            "Rollout wave assigned before the rollout: 1, 2 or 3, or 0 if the "
            f"{th.unit_noun} had not adopted by the end of the data"
        )
        noun = th.unit_noun
        context = (
            f"{th.program.capitalize()} was rolled out in three waves set before the rollout: "
            f"wave 1 {noun}s started in period 3, wave 2 in period 5 and wave 3 in period 7; the "
            f"remaining {noun}s had not adopted by period {n_periods - 1}. Earlier waves were the "
            f"{noun}s that were ready sooner, and managers expect the benefit to build as staff "
            f"get used to it. The question is the average effect over all {noun}-periods with "
            f"{th.program} active. Every {noun} is observed in every period 0-{n_periods - 1}."
        )
        truth = Truth(round(truth_effect, 4), "ATT", True, ["staggered_did"])
        truth.details = {"twfe_estimate": round(twfe.estimate, 4), "slope_per_period": slope}
        return df, dictionary, context, truth, [col, th.size], _panel_roles(th)

    return _redraw("staggered_adoption", draw)


CROSS = {
    "ambiguous_narrative": _ambiguous_narrative,
    "competing_instruments": _competing_instruments,
    "conditional_instrument": _conditional_instrument,
    "overlap_failure": _overlap_failure,
    "mediator_trap": _mediator_trap,
}
PANEL = {
    "pretrend_last_period": _pretrend_last_period,
    "pretrend_subgroup": _pretrend_subgroup,
    "staggered_adoption": _staggered_adoption,
}


def make_hard_scenario(family: str, index: int, seed: int = 0) -> Scenario:
    if family not in HARD_FAMILIES:
        raise ValueError(f"Unknown hard family {family!r}")
    k = HARD_FAMILIES.index(family)
    rng = np.random.default_rng([seed, 100 + k, index])
    if family in PANEL:
        pt = PANEL_THEMES[index % len(PANEL_THEMES)]
        df, dictionary, context, truth, pre, roles = PANEL[family](pt, index, rng)
        question = pt.question
    else:
        th = THEMES[(index + k) % len(THEMES)]
        df, dictionary, context, truth, pre, roles = CROSS[family](th, index, rng)
        question = th.question
    return Scenario(
        f"{family}-{index:02d}",
        family,
        question,
        context,
        df,
        dictionary,
        roles,
        pre,
        truth,
        tier="hard",
    )
