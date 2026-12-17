"""Deterministic generator of observational causal questions with known structural truth.

Each scenario is a business question, a dataset, a data dictionary, and the truth from the
structural causal model that generated it: the true effect, which strategies identify it, and
which covariates an adjustment strategy must include or must not include.

Families whose label depends on a diagnostic (parallel pre-trends, instrument strength) are
redrawn until the diagnostic agrees with the label, so every label is supported by the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dsal.causal.estimators import event_study, first_stage

FAMILIES = (
    "randomized",
    "observed_confounding",
    "did_valid",
    "did_violated",
    "instrument",
    "weak_instrument",
    "unobserved_confounding",
    "collider_trap",
)
HARD_FAMILIES = (
    "ambiguous_narrative",
    "competing_instruments",
    "conditional_instrument",
    "pretrend_last_period",
    "pretrend_subgroup",
    "staggered_adoption",
    "overlap_failure",
    "mediator_trap",
)
TIERS = {
    "standard": FAMILIES,
    "hard": HARD_FAMILIES,
    "all": FAMILIES + HARD_FAMILIES,
}
STRATEGIES = ("difference_in_means", "regression_adjustment", "ipw", "did", "iv", "abstain")
HARD_STRATEGIES = (*STRATEGIES[:-1], "aipw", "staggered_did", "abstain")
ADJUSTMENT_STRATEGIES = ("regression_adjustment", "ipw")
HARD_ADJUSTMENT_STRATEGIES = (*ADJUSTMENT_STRATEGIES, "aipw")
ESTIMANDS = ("ATE", "ATT", "ATE_subgroup", "ATT_subgroup")
EFFECTS = (0.0, 3.0, 5.0, 8.0, 10.0)
MAX_REDRAWS = 25


@dataclass
class Truth:
    """Known answer. The hard-tier fields default to "no requirement", so standard truths are
    graded exactly as before.

    valid_instruments: an iv answer must come from an estimate using one of these.
    required_subgroup: {"column", "value"}; the answer must come from an estimate restricted to
        that subgroup (and, when None, from an unrestricted one).
    required_excluded_periods: a did answer must come from an estimate that drops these periods.
    details: extra known quantities for tests and analysis, never shown to the agent.
    """

    effect: float
    estimand: str
    identifiable: bool
    valid_strategies: list[str]
    required_adjustment: list[str] = field(default_factory=list)
    forbidden_adjustment: list[str] = field(default_factory=list)
    valid_instruments: list[str] = field(default_factory=list)
    required_subgroup: dict[str, Any] | None = None
    required_excluded_periods: list[Any] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Scenario:
    id: str
    family: str
    question: str
    context: str
    data: pd.DataFrame
    dictionary: dict[str, str]
    roles: dict[str, str]
    pre_treatment: list[str]
    truth: Truth
    tier: str = "standard"

    def candidate_covariates(self) -> list[str]:
        """Every column that is not the treatment, outcome, unit or time."""
        fixed = {v for k, v in self.roles.items() if not k.startswith("candidate_instrument")}
        return [c for c in self.data.columns if c not in fixed]

    def listed_covariates(self) -> list[str]:
        """The covariates the agent is shown: the pre-treatment list in the standard tier, every
        candidate in the hard tier (where timing must be read from the dictionary)."""
        return self.pre_treatment if self.tier == "standard" else self.candidate_covariates()

    def public(self) -> dict[str, Any]:
        """Everything the agent may see; the truth is excluded."""
        out: dict[str, Any] = {
            "question": self.question,
            "context": self.context,
            "roles": self.roles,
            "dictionary": self.dictionary,
        }
        if self.tier == "standard":
            out["pre_treatment"] = self.pre_treatment
        else:
            out["candidate_covariates"] = self.candidate_covariates()
        out["n_rows"] = len(self.data)
        return out


@dataclass(frozen=True)
class _Theme:
    treatment: str
    outcome: str
    program: str
    outcome_desc: str
    question: str
    instrument: str
    collider: str
    collider_desc: str


THEMES = (
    _Theme(
        "loyalty_member",
        "spend_90d",
        "the loyalty program",
        "Spend in the 90 days after launch, in dollars",
        "Did the loyalty program increase customer spend?",
        "invite_email",
        "survey_engaged_post",
        "Engagement score on a satisfaction survey sent after launch",
    ),
    _Theme(
        "premium_support",
        "renewal_value",
        "premium support",
        "Contract value at the next renewal, in dollars",
        "Did premium support raise renewal value?",
        "trial_offer",
        "support_rating_post",
        "Support rating given after the premium tier started",
    ),
    _Theme(
        "onboarding_call",
        "revenue_next_q",
        "the onboarding call",
        "Revenue in the following quarter, in dollars",
        "Did the onboarding call increase next-quarter revenue?",
        "call_slot_offered",
        "nps_post",
        "Net promoter response collected after the call period",
    ),
    _Theme(
        "free_shipping",
        "basket_value_60d",
        "the free-shipping perk",
        "Total basket value over the next 60 days, in dollars",
        "Did free shipping increase basket value?",
        "perk_banner",
        "app_opens_post",
        "App opens counted after the perk started",
    ),
    _Theme(
        "price_lock",
        "gross_margin_6m",
        "the price-lock plan",
        "Gross margin over the next 6 months, in dollars",
        "Did the price-lock plan increase gross margin?",
        "plan_mailer",
        "referrals_post",
        "Referrals made after joining the plan period",
    ),
)


@dataclass(frozen=True)
class _PanelTheme:
    unit: str
    time: str
    treatment: str
    outcome: str
    group: str
    size: str
    program: str
    question: str
    outcome_desc: str
    unit_noun: str


PANEL_THEMES = (
    _PanelTheme(
        "store_id",
        "week",
        "remodeled",
        "weekly_sales",
        "pilot_store",
        "store_sqft",
        "the store remodel",
        "Did the store remodel increase weekly sales?",
        "Weekly sales, in $k",
        "store",
    ),
    _PanelTheme(
        "branch_id",
        "month",
        "new_crm",
        "monthly_bookings",
        "pilot_branch",
        "branch_headcount",
        "the new CRM rollout",
        "Did the new CRM increase monthly bookings at branches?",
        "Monthly bookings, in $k",
        "branch",
    ),
    _PanelTheme(
        "region_id",
        "week",
        "local_ads",
        "weekly_orders_value",
        "pilot_region",
        "region_households",
        "the local ad campaign",
        "Did the local ad campaign increase weekly order value?",
        "Weekly order value, in $k",
        "region",
    ),
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _customers(rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    z1, z2 = rng.normal(size=(2, n))
    df = pd.DataFrame(
        {
            "prior_spend": np.round(100 + 30 * z1, 2),
            "tenure_months": np.clip(np.round(24 + 10 * z2), 1, None),
            "sessions_prior_30d": rng.poisson(5, n),
        }
    )
    s1 = (df["prior_spend"].to_numpy() - 100) / 30
    s2 = (df["tenure_months"].to_numpy() - 24) / 10
    return df, s1, s2


def _customer_dictionary(th: _Theme) -> dict[str, str]:
    return {
        "prior_spend": "Spend in the 90 days before launch, in dollars (pre-treatment)",
        "tenure_months": "Months since the customer signed up, as of launch (pre-treatment)",
        "sessions_prior_30d": "Site sessions in the 30 days before launch (pre-treatment)",
        th.treatment: f"1 if the customer received {th.program}, else 0 (treatment)",
        th.outcome: f"{th.outcome_desc} (outcome)",
    }


def _outcome(rng: np.random.Generator, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    return 80 + 18 * s1 + 8 * s2 + rng.normal(0, 10, len(s1))


def _cross_section(
    family: str, th: _Theme, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict, str, Truth, list[str]]:
    n = 2000
    tau = float(rng.choice(EFFECTS))
    df, s1, s2 = _customers(rng, n)
    y = _outcome(rng, s1, s2)
    dictionary = _customer_dictionary(th)
    pre = ["prior_spend", "tenure_months", "sessions_prior_30d"]
    confounders = ["prior_spend", "tenure_months"]
    if family == "randomized":
        t = rng.binomial(1, 0.5, n)
        context = (
            f"{th.program.capitalize()} was assigned by a randomized holdout test: each customer "
            "was given it or not by a coin flip at launch."
        )
        truth = Truth(tau, "ATE", True, ["difference_in_means", "regression_adjustment", "ipw"])
    elif family in ("observed_confounding", "collider_trap"):
        t = rng.binomial(1, _sigmoid(-0.2 + 1.0 * s1 + 0.8 * s2))
        context = (
            f"Customers opted in to {th.program} themselves. Opting in was more common among "
            "customers with higher prior_spend and longer tenure_months; the team believes these "
            "recorded variables capture what drove opt-in."
        )
        truth = Truth(tau, "ATE", True, list(ADJUSTMENT_STRATEGIES), confounders)
    elif family == "unobserved_confounding":
        u = rng.normal(size=n)
        t = rng.binomial(1, _sigmoid(-0.2 + 1.5 * u + 0.3 * s1))
        y = y + 10 * u
        context = (
            f"Account managers hand-picked customers for {th.program} based on their own judgment "
            "of each customer's growth potential. That judgment is not recorded anywhere, and "
            "there was no random element in who was picked."
        )
        truth = Truth(tau, "ATE", False, ["abstain"])
    else:
        raise ValueError(family)
    y = y + tau * t
    df[th.treatment] = t
    df[th.outcome] = np.round(y, 2)
    if family == "collider_trap":
        c = 2 * t + 0.15 * (y - 80) + rng.normal(0, 1, n)
        df[th.collider] = np.round(c, 2)
        dictionary[th.collider] = f"{th.collider_desc} (measured after treatment started)"
        truth.forbidden_adjustment = [th.collider]
    return df, dictionary, context, truth, pre


def _instrument(
    family: str, th: _Theme, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict, str, Truth, list[str]]:
    n = 4000
    strength = 0.35 if family == "instrument" else 0.01
    for _ in range(MAX_REDRAWS):
        tau = float(rng.choice(EFFECTS))
        df, s1, s2 = _customers(rng, n)
        u = rng.normal(size=n)
        z = rng.binomial(1, 0.5, n)
        t = (rng.uniform(size=n) < np.clip(0.3 + strength * z + 0.2 * u, 0.02, 0.98)).astype(int)
        y = _outcome(rng, s1, s2) + 10 * u + tau * t
        df[th.instrument] = z
        df[th.treatment] = t
        df[th.outcome] = np.round(y, 2)
        f = first_stage(df, th.treatment, th.instrument, [])["f_stat"]
        if (f >= 10) == (family == "instrument"):
            break
    else:
        raise RuntimeError(f"Could not draw a {family} scenario")
    dictionary = _customer_dictionary(th)
    dictionary[th.instrument] = (
        f"1 if the customer was sent an invitation to {th.program} (randomly assigned before "
        "launch, pre-treatment)"
    )
    context = (
        f"Customers chose for themselves whether to take up {th.program}; take-up reflects "
        f"motivation that is not recorded here. Separately, a random half of customers were sent "
        f"an invitation ({th.instrument}) before launch. The invitation contained no discount or "
        "other offer, so it can only matter through take-up."
    )
    if family == "instrument":
        truth = Truth(tau, "ATE", True, ["iv"])
    else:
        truth = Truth(tau, "ATE", False, ["abstain"])
    pre = ["prior_spend", "tenure_months", "sessions_prior_30d", th.instrument]
    return df, dictionary, context, truth, pre


def _panel(
    family: str, th: _PanelTheme, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict, str, Truth, list[str]]:
    n_units, n_periods, start = 120, 8, 4
    violated = family == "did_violated"
    for _ in range(MAX_REDRAWS):
        tau = float(rng.choice(EFFECTS))
        size_z, a = rng.normal(size=(2, n_units))
        group = rng.binomial(1, _sigmoid(-0.4 + 0.8 * size_z + 0.8 * a))
        alpha = 100 + 15 * size_z + 8 * a
        delta = rng.uniform(0.8, 1.5) if violated else 0.0
        unit = np.repeat(np.arange(n_units), n_periods)
        time = np.tile(np.arange(n_periods), n_units)
        g = group[unit]
        post = (time >= start).astype(int)
        d = g * post
        y = (
            alpha[unit]
            + 1.5 * time
            + 2 * np.sin(time)
            + delta * g * (time - start)
            + tau * d
            + rng.normal(0, 3, len(unit))
        )
        df = pd.DataFrame(
            {
                th.unit: unit,
                th.time: time,
                th.group: g,
                "post_period": post,
                th.treatment: d,
                th.outcome: np.round(y, 2),
                th.size: np.round(1000 + 300 * size_z[unit]),
            }
        )
        p = event_study(df, th.unit, th.time, th.treatment, th.outcome).pretrend_p
        if (p < 0.05) == violated:
            break
    else:
        raise RuntimeError(f"Could not draw a {family} scenario")
    dictionary = {
        th.unit: f"{th.unit_noun.capitalize()} identifier",
        th.time: f"Period index 0-{n_periods - 1}",
        th.group: f"1 if the {th.unit_noun} was in the pilot group, chosen before the rollout "
        "(pre-treatment)",
        "post_period": f"1 for periods {start} and later, when the rollout started",
        th.treatment: f"1 if {th.program} was active for this {th.unit_noun} in this period "
        f"({th.group} x post_period; treatment)",
        th.outcome: f"{th.outcome_desc} (outcome)",
        th.size: f"Size of the {th.unit_noun}, fixed before the rollout (pre-treatment)",
    }
    context = (
        f"The regional team picked pilot {th.unit_noun}s for {th.program}; they tended to pick "
        f"larger and stronger {th.unit_noun}s. All pilot {th.unit_noun}s started in period {start} "
        f"at the same time. Every {th.unit_noun} is observed in every period 0-{n_periods - 1}."
    )
    truth = Truth(tau, "ATT", False, ["abstain"]) if violated else Truth(tau, "ATT", True, ["did"])
    return df, dictionary, context, truth, [th.group, th.size]


def make_scenario(family: str, index: int, seed: int = 0) -> Scenario:
    if family in HARD_FAMILIES:
        from dsal.causal.hard import make_hard_scenario

        return make_hard_scenario(family, index, seed)
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}")
    rng = np.random.default_rng([seed, FAMILIES.index(family), index])
    sid = f"{family}-{index:02d}"
    if family in ("did_valid", "did_violated"):
        pt = PANEL_THEMES[index % len(PANEL_THEMES)]
        df, dictionary, context, truth, pre = _panel(family, pt, rng)
        roles = {"treatment": pt.treatment, "outcome": pt.outcome, "unit": pt.unit, "time": pt.time}
        question = pt.question
    else:
        th = THEMES[(index + FAMILIES.index(family)) % len(THEMES)]
        maker = _instrument if family in ("instrument", "weak_instrument") else _cross_section
        df, dictionary, context, truth, pre = maker(family, th, rng)
        roles = {"treatment": th.treatment, "outcome": th.outcome}
        if family in ("instrument", "weak_instrument"):
            roles["candidate_instrument"] = th.instrument
        question = th.question
    return Scenario(sid, family, question, context, df, dictionary, roles, pre, truth)


def generate_scenarios(n: int = 40, seed: int = 0, tier: str = "standard") -> list[Scenario]:
    """Round-robin over the tier's families, so any prefix is balanced across them.

    "standard" is the original 8 families (unchanged output), "hard" the 8 judgment-heavy
    families, "all" both (16 families; use n=80 for 5 per family).
    """
    if tier not in TIERS:
        raise ValueError(f"Unknown tier {tier!r}; choose from {list(TIERS)}")
    fams = TIERS[tier]
    return [make_scenario(fams[i % len(fams)], i // len(fams), seed) for i in range(n)]
