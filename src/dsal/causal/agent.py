"""Causal inference agent: the model chooses a strategy or abstains; deterministic code estimates.

Every tool result gets a step number and is recorded, so the evaluator can check that the numbers
in the conclusion were copied from a tool and that the cited steps exist. Two non-LLM baselines
use the same tools: `adjust_all` (regression on every pre-treatment covariate) and
`design_rules` (DiD or IV when the data has that shape, gated on the pre-trend test or first-stage
F, otherwise regression adjustment). On the hard tier the same rules use every candidate covariate,
pick the candidate instrument with the strongest first stage, and fall back to two-way fixed
effects when adoption is staggered.

Hard-tier scenarios get an extended prompt, extra tools, and an `estimand` field in conclude; the
same toolset is exposed for every hard scenario, so which tools are present gives no hint about the
answer. Standard-tier prompts, tools and schemas are unchanged.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dsal.agent_loop import Episode, Tool, ToolStep, run_tool_agent
from dsal.causal import estimators as est
from dsal.causal.simulator import ESTIMANDS, HARD_STRATEGIES, STRATEGIES, Scenario
from dsal.llm import ChatModel
from dsal.tracing import Emit, null_emit

BASELINES = ("adjust_all", "design_rules")
STRATEGY_ALIASES = {
    "naive": "difference_in_means",
    "naive_difference": "difference_in_means",
    "difference": "difference_in_means",
    "regression": "regression_adjustment",
    "ols": "regression_adjustment",
    "backdoor": "regression_adjustment",
    "backdoor_adjustment": "regression_adjustment",
    "inverse_propensity_weighting": "ipw",
    "augmented_inverse_propensity_weighting": "aipw",
    "difference_in_differences": "did",
    "diff_in_diff": "did",
    "2sls": "iv",
    "two_sls": "iv",
    "instrumental_variables": "iv",
    "none": "abstain",
    "twfe": "did",
    "two_way_fixed_effects": "did",
    "staggered": "staggered_did",
    "callaway_santanna": "staggered_did",
    "callaway_sant_anna": "staggered_did",
    "group_time_did": "staggered_did",
}

SYSTEM = """You are a careful causal inference analyst. You answer one causal question about a \
dataset by choosing an identification strategy, or by abstaining when the data cannot support a \
causal answer.

Rules:
- Never compute statistics yourself. Every number in your conclusion must be copied from a tool \
result, and you cite the step numbers of the results you relied on.
- Start with describe_data. Read how the treatment was assigned and which variables were measured \
before treatment.
- Strategies:
  difference_in_means: only when treatment was randomized.
  regression_adjustment or ipw: when every common cause of treatment and outcome is recorded. \
Adjust only for pre-treatment variables; never adjust for variables measured after treatment \
started.
  did: panel data where treated and comparison units had parallel trends before treatment. Run \
pretrend_test first.
  iv: a randomly assigned instrument that affects the outcome only through the treatment, with a \
first-stage F of at least 10. Run first_stage first.
  abstain: when the needed assumption fails or cannot be defended from the description, for \
example treatment chosen on unrecorded information with no valid instrument, diverging \
pre-trends, or a weak instrument.
- Abstaining when warranted is a correct answer; a confident wrong estimate is the worst outcome.
- On conclude, optionally report identifiability_probability: your probability from 0 to 1 that the
  requested causal estimand is identifiable under the stated assumptions. This is confidence in
  whether the design supports the estimand, not confidence in the numerical estimate.
- Finish by calling conclude. When you abstain, omit estimate, ci_low and ci_high."""

SYSTEM_HARD = (
    SYSTEM
    + """

Additional rules for this dataset:
- describe_data lists candidate_covariates: every column other than the treatment, outcome, unit \
and time. It is not a list of safe controls. When each variable was measured is stated in the data \
dictionary; read it before adjusting for anything.
- Answer the question that was asked. For a total effect, do not adjust for anything the treatment \
itself changes.
- Sample restrictions: naive_difference, regression_adjustment, ipw, balance_check, did_estimate \
and pretrend_test accept subgroup_column and subgroup_value; did_estimate and pretrend_test also \
accept exclude_periods. A restriction changes what is estimated: when your estimate comes from a \
subgroup, set estimand to ATE_subgroup or ATT_subgroup and name the subgroup in your reasoning. \
Restrict only when the effect for that subgroup answers the question, and drop periods only for a \
reason you can state from the description.
- staggered_did: panel data where units start treatment in different periods. It supports \
never-treated or not-yet-treated comparison units. Not-yet-treated estimates cover only treated \
unit-periods with at least two untreated controls. On such data did_estimate returns the \
two-way fixed-effects coefficient.
- instrument_diagnostics compares candidate instruments: first stage, balance on observed \
covariates, each instrument's own estimate, and an over-identification test. A strong first stage \
does not make an instrument valid: it must also be as good as randomly assigned (possibly given \
covariates you pass) and affect the outcome only through the treatment.
- overlap_by_group shows the treated share, raw propensity range, effective sample sizes, and \
clipped inverse-probability weight diagnostics within each segment value. These diagnostics do \
not establish identification. Where a segment has almost no treated or untreated units, the \
effect is not identified from these data.
- aipw: cross-fitted augmented inverse-propensity weighting for an ATE. It uses a logistic \
propensity model and separate linear outcome models for each treatment arm. Under \
unconfoundedness and adequate overlap, it is consistent if the propensity model is correct or both \
outcome models are correct. Clipping can invalidate the correct-propensity condition if it \
truncates true values. It does not make those assumptions true; inspect its overlap and clipping \
diagnostics. When rows repeat within independent groups, pass the cluster column to keep each group \
in one cross-fitting fold and use cluster-robust inference. This does not fix unmeasured confounding, \
poor overlap, or unreliable inference with few clusters.
- ovb_sensitivity: for cross-sectional linear OLS only, report how strong omitted confounding \
  must be to reduce the estimate to zero or remove statistical significance. This uses classical \
  OLS standard errors, not the robust interval from regression_adjustment. It does not test \
  whether confounding exists or make an estimate causal. If the study description says that an \
  unrecorded common cause affects treatment and outcome, abstain even if the sensitivity values \
  look large.
- In conclude, set estimand to ATE, ATT, ATE_subgroup or ATT_subgroup; omit it when abstaining."""
)

_COVARIATES = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Column names to adjust for.",
}
_INSTRUMENT = {"type": "string", "description": "Column to use as the instrument."}
_SUBGROUP = {
    "subgroup_column": {
        "type": "string",
        "description": "Optional: restrict to rows where this column equals subgroup_value.",
    },
    "subgroup_value": {"type": "number", "description": "Value of subgroup_column to keep."},
}
_EXCLUDE = {
    "exclude_periods": {
        "type": "array",
        "items": {"type": "integer"},
        "description": "Optional: periods to drop from the panel.",
    }
}

CONCLUDE_PARAMS = {
    "type": "object",
    "properties": {
        "strategy": {"type": "string", "enum": list(STRATEGIES)},
        "estimate": {"type": "number", "description": "Omit when abstaining."},
        "ci_low": {"type": "number", "description": "Omit when abstaining."},
        "ci_high": {"type": "number", "description": "Omit when abstaining."},
        "identifiability_probability": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "Optional probability from 0 to 1 that the requested estimand is identifiable.",
        },
        "adjustment_set": {"type": "array", "items": {"type": "string"}},
        "reasoning": {"type": "string"},
        "cited_tool_steps": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["strategy", "reasoning", "cited_tool_steps"],
}
CONCLUDE_PARAMS_HARD = {
    **CONCLUDE_PARAMS,
    "properties": {
        **CONCLUDE_PARAMS["properties"],
        "strategy": {"type": "string", "enum": list(HARD_STRATEGIES)},
        "estimand": {
            "type": "string",
            "enum": list(ESTIMANDS),
            "description": "Population the estimate is for. Omit when abstaining.",
        },
    },
}


@dataclass
class Conclusion:
    strategy: str | None
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    adjustment_set: list[str] = field(default_factory=list)
    reasoning: str = ""
    cited_tool_steps: list[int] = field(default_factory=list)
    estimand: str | None = None
    identifiability_probability: float | None = None
    identifiability_probability_invalid: bool = False


@dataclass
class CausalResult:
    scenario_id: str
    conclusion: Conclusion | None
    steps: list[ToolStep] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    stopped_reason: str = "final"
    repairs: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _float(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if np.isfinite(v) else None


def _probability(x: Any) -> float | None:
    """Read an optional probability. Invalid values are excluded from calibration metrics."""
    if isinstance(x, bool):
        return None
    value = _float(x)
    return value if value is not None and 0 <= value <= 1 else None


def _str_list(x: Any) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [s.strip() for s in x.split(",") if s.strip()]
    return [str(s).strip() for s in x if str(s).strip()]


def _int_list(x: Any) -> list[int]:
    out = []
    for v in x if isinstance(x, list) else _str_list(x):
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return out


def normalize_strategy(s: Any) -> str | None:
    if s is None:
        return None
    key = str(s).strip().lower().replace("-", "_").replace(" ", "_")
    key = STRATEGY_ALIASES.get(key, key)
    return key if key in HARD_STRATEGIES else None


def parse_conclusion(args: dict[str, Any] | None) -> Conclusion | None:
    if args is None:
        return None
    raw_probability = args.get("identifiability_probability")
    probability = _probability(raw_probability)
    return Conclusion(
        strategy=normalize_strategy(args.get("strategy")),
        estimate=_float(args.get("estimate")),
        ci_low=_float(args.get("ci_low")),
        ci_high=_float(args.get("ci_high")),
        adjustment_set=_str_list(args.get("adjustment_set")),
        reasoning=str(args.get("reasoning") or ""),
        cited_tool_steps=_int_list(args.get("cited_tool_steps")),
        estimand=str(args["estimand"]).strip() if args.get("estimand") else None,
        identifiability_probability=probability,
        identifiability_probability_invalid=(raw_probability is not None and probability is None),
    )


def _summary(sc: Scenario) -> dict[str, Any]:
    out = {}
    for c in sc.data.columns:
        x = sc.data[c]
        if set(x.unique()) <= {0, 1}:
            out[c] = {"share_1": round(float(x.mean()), 4)}
        else:
            out[c] = {
                k: round(float(v), 3)
                for k, v in x.describe()[["mean", "std", "min", "max"]].items()
            }
    return out


class CausalTools:
    """Tool functions bound to one scenario, with a registry of every result they return."""

    def __init__(self, scenario: Scenario):
        self.sc = scenario
        self.results: list[dict[str, Any]] = []
        r = scenario.roles
        self.t, self.y = r["treatment"], r["outcome"]
        self.hard = scenario.tier != "standard"

    def _fixed_roles(self) -> set[str]:
        return {v for k, v in self.sc.roles.items() if not k.startswith("candidate_instrument")}

    def _covariates(self, covariates: Any) -> list[str]:
        covs = _str_list(covariates)
        roles = self._fixed_roles()
        bad = [c for c in covs if c not in self.sc.data.columns]
        if bad:
            raise ValueError(f"Unknown columns {bad}. Columns: {list(self.sc.data.columns)}")
        if roles & set(covs):
            raise ValueError(
                f"Cannot adjust for treatment, outcome, unit or time: {roles & set(covs)}"
            )
        return list(dict.fromkeys(covs))

    def _panel(self) -> tuple[str, str]:
        if "unit" not in self.sc.roles:
            raise ValueError("This dataset has no unit/time panel structure")
        return self.sc.roles["unit"], self.sc.roles["time"]

    def _rows(
        self, subgroup_column: Any = None, subgroup_value: Any = None, exclude_periods: Any = None
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """The data after an optional subgroup restriction and period exclusion."""
        df = self.sc.data
        sample: dict[str, Any] = {"subgroup": None, "excluded_periods": []}
        if subgroup_column not in (None, ""):
            col = str(subgroup_column)
            if col not in df.columns:
                raise ValueError(f"Unknown column {col!r}. Columns: {list(df.columns)}")
            if col in self._fixed_roles():
                raise ValueError("Cannot take a subgroup on treatment, outcome, unit or time")
            v = _float(subgroup_value)
            if v is None:
                raise ValueError("Give a numeric subgroup_value together with subgroup_column")
            v = int(v) if v.is_integer() else v
            mask = df[col].to_numpy() == v
            if not mask.any():
                values = sorted({_py_value(x) for x in df[col].unique()})[:10]
                raise ValueError(f"No rows with {col} == {v}; values include {values}")
            df = df[mask]
            sample["subgroup"] = {"column": col, "value": v}
        excluded = sorted(set(_int_list(exclude_periods)))
        if excluded:
            _, time = self._panel()
            df = df[~df[time].isin(excluded)]
            sample["excluded_periods"] = excluded
        return df, sample

    def _record(self, tool: str, payload: dict[str, Any], **meta: Any) -> str:
        step = len(self.results) + 1
        self.results.append({"step": step, "tool": tool, **meta})
        return json.dumps({"step": step, **payload}, default=str)

    def _estimate(
        self,
        tool: str,
        e: est.Estimate,
        covariates: list[str],
        sample: dict[str, Any] | None = None,
        dropped: list[str] | None = None,
        **meta: Any,
    ) -> str:
        sample = sample or {"subgroup": None, "excluded_periods": []}
        payload = e.to_dict()
        if sample["subgroup"] or sample["excluded_periods"] or dropped:
            payload["sample"] = {**sample, "dropped_constant_covariates": dropped or []}
        return self._record(
            tool,
            payload,
            strategy=e.method,
            estimate=e.estimate,
            ci_low=e.ci_low,
            ci_high=e.ci_high,
            covariates=covariates,
            subgroup=sample["subgroup"],
            excluded_periods=sample["excluded_periods"],
            **meta,
        )

    def _subset_covariates(
        self, covariates: Any, subgroup_column: Any, subgroup_value: Any
    ) -> tuple[pd.DataFrame, dict[str, Any], list[str], list[str]]:
        covs = self._covariates(covariates)
        df, sample = self._rows(subgroup_column, subgroup_value)
        kept = [c for c in covs if df[c].nunique() > 1] if self.hard else covs
        return df, sample, kept, [c for c in covs if c not in kept]

    def describe_data(self) -> str:
        return self._record("describe_data", {**self.sc.public(), "summary": _summary(self.sc)})

    def naive_difference(self, subgroup_column: Any = None, subgroup_value: Any = None) -> str:
        df, sample = self._rows(subgroup_column, subgroup_value)
        return self._estimate(
            "naive_difference", est.naive_difference(df, self.t, self.y), [], sample
        )

    def regression_adjustment(
        self, covariates: Any = None, subgroup_column: Any = None, subgroup_value: Any = None
    ) -> str:
        df, sample, covs, dropped = self._subset_covariates(
            covariates, subgroup_column, subgroup_value
        )
        e = est.regression_adjustment(df, self.t, self.y, covs)
        return self._estimate("regression_adjustment", e, covs, sample, dropped)

    def ipw(
        self, covariates: Any = None, subgroup_column: Any = None, subgroup_value: Any = None
    ) -> str:
        df, sample, covs, dropped = self._subset_covariates(
            covariates, subgroup_column, subgroup_value
        )
        return self._estimate("ipw", est.ipw(df, self.t, self.y, covs), covs, sample, dropped)

    def aipw(
        self,
        covariates: Any = None,
        subgroup_column: Any = None,
        subgroup_value: Any = None,
        cluster: Any = None,
    ) -> str:
        df, sample, covs, dropped = self._subset_covariates(
            covariates, subgroup_column, subgroup_value
        )
        estimate = est.cross_fitted_aipw(df, self.t, self.y, covs, cluster=cluster)
        metadata = {"cluster": cluster} if cluster is not None else {}
        return self._estimate("aipw", estimate, covs, sample, dropped, **metadata)

    def ovb_sensitivity(
        self,
        covariates: Any = None,
        r2_treatment: Any = None,
        r2_outcome: Any = None,
    ) -> str:
        covs = self._covariates(covariates)
        out = est.ols_ovb_sensitivity(
            self.sc.data,
            self.t,
            self.y,
            covs,
            r2_treatment=r2_treatment,
            r2_outcome=r2_outcome,
        )
        return self._record("ovb_sensitivity", out, covariates=covs)

    def balance_check(
        self, covariates: Any = None, subgroup_column: Any = None, subgroup_value: Any = None
    ) -> str:
        df, sample, covs, dropped = self._subset_covariates(
            covariates, subgroup_column, subgroup_value
        )
        out = est.overlap(df, self.t, covs)
        if sample["subgroup"] or dropped:
            out["sample"] = {**sample, "dropped_constant_covariates": dropped}
        return self._record("balance_check", out)

    def did_estimate(
        self,
        exclude_periods: Any = None,
        subgroup_column: Any = None,
        subgroup_value: Any = None,
    ) -> str:
        unit, time = self._panel()
        df, sample = self._rows(subgroup_column, subgroup_value, exclude_periods)
        e = est.did(df, unit, time, self.t, self.y, allow_staggered=self.hard)
        return self._estimate("did_estimate", e, [], sample)

    def pretrend_test(
        self,
        exclude_periods: Any = None,
        subgroup_column: Any = None,
        subgroup_value: Any = None,
    ) -> str:
        unit, time = self._panel()
        df, sample = self._rows(subgroup_column, subgroup_value, exclude_periods)
        out = est.event_study(df, unit, time, self.t, self.y).to_dict(include_honest_did=True)
        if sample["subgroup"] or sample["excluded_periods"]:
            out["sample"] = sample
        return self._record("pretrend_test", out)

    def first_stage(self, instrument: str = "", covariates: Any = None) -> str:
        covs = self._covariates(covariates)
        self._covariates([instrument])
        return self._record("first_stage", est.first_stage(self.sc.data, self.t, instrument, covs))

    def iv_estimate(self, instrument: str = "", covariates: Any = None) -> str:
        covs = self._covariates(covariates)
        self._covariates([instrument])
        e = est.two_sls(self.sc.data, self.t, self.y, instrument, covs)
        return self._estimate("iv_estimate", e, covs, instrument=instrument)

    def instrument_diagnostics(self, instruments: Any = None, covariates: Any = None) -> str:
        zs = self._covariates(instruments)
        covs = self._covariates(covariates)
        if set(zs) & set(covs):
            raise ValueError("A column cannot be both an instrument and a covariate")
        check = [c for c in self.sc.candidate_covariates() if c not in zs and c not in covs]
        out = est.instrument_diagnostics(self.sc.data, self.t, self.y, zs, covs, check)
        return self._record("instrument_diagnostics", out)

    def staggered_did(self, comparison_group: str = "never_treated") -> str:
        unit, time = self._panel()
        e = est.staggered_did(
            self.sc.data, unit, time, self.t, self.y, comparison_group=comparison_group
        )
        return self._estimate("staggered_did", e, [], comparison_group=comparison_group)

    def overlap_by_group(self, by: str = "", covariates: Any = None, clip: float = 0.01) -> str:
        covs = self._covariates(covariates)
        self._covariates([by])
        return self._record(
            "overlap_by_group", est.overlap_by_group(self.sc.data, self.t, covs, by, clip=clip)
        )

    def tools(self) -> list[Tool]:
        empty = {"type": "object", "properties": {}}
        covs = {"type": "object", "properties": {"covariates": _COVARIATES}}
        iv = {
            "type": "object",
            "properties": {"instrument": _INSTRUMENT, "covariates": _COVARIATES},
            "required": ["instrument"],
        }
        if self.hard:
            sub = {"type": "object", "properties": dict(_SUBGROUP)}
            covs = {"type": "object", "properties": {"covariates": _COVARIATES, **_SUBGROUP}}
            aipw_params = {
                "type": "object",
                "properties": {
                    **covs["properties"],
                    "cluster": {
                        "type": "string",
                        "description": "Optional cluster identifier for repeated observations within independent groups.",
                    },
                },
            }
            panel = {"type": "object", "properties": {**_EXCLUDE, **_SUBGROUP}}
        else:
            sub = panel = empty
            aipw_params = covs
        base = [
            Tool(
                "describe_data",
                "Question, assignment context, data dictionary (which variables are "
                "pre-treatment), roles, and summary statistics.",
                empty,
                self.describe_data,
            ),
            Tool(
                "naive_difference",
                "Difference in mean outcome between treated and untreated rows.",
                sub,
                self.naive_difference,
            ),
            Tool(
                "regression_adjustment",
                "OLS of outcome on treatment plus the given covariates (robust SE).",
                covs,
                self.regression_adjustment,
            ),
            Tool(
                "ipw",
                "Inverse-propensity-weighted effect with a logistic propensity on the given "
                "covariates, plus overlap and balance diagnostics.",
                covs,
                self.ipw,
            ),
            Tool(
                "balance_check",
                "Propensity overlap and standardized mean differences before and after weighting.",
                covs,
                self.balance_check,
            ),
            Tool(
                "did_estimate",
                "Two-way fixed-effects difference-in-differences on panel data (clustered SE).",
                panel,
                self.did_estimate,
            ),
            Tool(
                "pretrend_test",
                "Event-study coefficients by period and a joint test that pre-treatment "
                "coefficients are zero (parallel pre-trends), plus ordered coefficient and "
                "clustered covariance inputs for HonestDiD sensitivity analysis when periods fit.",
                panel,
                self.pretrend_test,
            ),
            Tool(
                "first_stage",
                "Regression of treatment on a candidate instrument: coefficient, F statistic, "
                "partial R^2.",
                iv,
                self.first_stage,
            ),
            Tool(
                "iv_estimate",
                "Two-stage least squares with the given instrument (robust SE), with first-stage "
                "F and the OLS estimate for comparison.",
                iv,
                self.iv_estimate,
            ),
        ]
        if not self.hard:
            return base
        return [
            *base,
            Tool(
                "instrument_diagnostics",
                "For each candidate instrument: first-stage F, a test of balance on the other "
                "candidate covariates given the covariates you pass, and its own 2SLS estimate; "
                "with two or more instruments, a Sargan over-identification test.",
                {
                    "type": "object",
                    "properties": {
                        "instruments": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Candidate instrument columns.",
                        },
                        "covariates": _COVARIATES,
                    },
                    "required": ["instruments"],
                },
                self.instrument_diagnostics,
            ),
            Tool(
                "staggered_did",
                "Group-time difference-in-differences for staggered adoption. Omit the optional "
                "comparison_group argument to use never-treated controls. The not-yet-treated "
                "option reports an average over supported treated unit-periods only.",
                {
                    "type": "object",
                    "properties": {
                        "comparison_group": {
                            "type": "string",
                            "enum": ["never_treated", "not_yet_treated"],
                            "description": "Optional. Defaults to never_treated. Use not_yet_treated to compare with units that remain untreated in each period.",
                        }
                    },
                },
                self.staggered_did,
            ),
            Tool(
                "overlap_by_group",
                "Treated share, raw propensity range, effective sample sizes, and clipped "
                "inverse-probability weight diagnostics within each segment value. Propensities "
                "come from logistic regression on the given covariates. These diagnostics do "
                "not establish identification.",
                {
                    "type": "object",
                    "properties": {
                        "by": {"type": "string", "description": "Segment column."},
                        "covariates": _COVARIATES,
                        "clip": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 0.5,
                            "exclusiveMinimum": True,
                            "exclusiveMaximum": True,
                            "description": "Optional propensity clip; defaults to 0.01.",
                        },
                    },
                    "required": ["by"],
                },
                self.overlap_by_group,
            ),
            Tool(
                "aipw",
                "Cross-fitted augmented inverse-propensity weighting for an ATE with a logistic "
                "propensity model, separate linear outcome models by treatment arm, overlap "
                "diagnostics, and an influence-function standard error. On hard-tier data, pass "
                "cluster for repeated observations within independent groups.",
                aipw_params,
                self.aipw,
            ),
            Tool(
                "ovb_sensitivity",
                "For cross-sectional linear OLS only: report Cinelli-Hazlett partial-R2 robustness "
                "values and conditional partial-R2 benchmarks. Optional r2_treatment and "
                "r2_outcome must be supplied together to calculate a hypothetical worst-direction "
                "adjusted estimate and interval. This does not prove that confounding is absent "
                "or establish causal identification.",
                {
                    "type": "object",
                    "properties": {
                        "covariates": _COVARIATES,
                        "r2_treatment": {
                            "type": "number",
                            "description": "Hypothesized partial R2 of omitted confounding with treatment, given observed covariates.",
                        },
                        "r2_outcome": {
                            "type": "number",
                            "description": "Hypothesized partial R2 of omitted confounding with outcome, given treatment and observed covariates.",
                        },
                    },
                },
                self.ovb_sensitivity,
            ),
        ]


def _py_value(x: Any) -> Any:
    return x.item() if isinstance(x, np.generic) else x


def conclude_tool(tier: str = "standard") -> Tool:
    return Tool(
        "conclude",
        "Finish with a strategy (or abstain), the estimate and 95% CI copied from a tool result, "
        "the adjustment set used, your reasoning, and the step numbers you relied on.",
        CONCLUDE_PARAMS if tier == "standard" else CONCLUDE_PARAMS_HARD,
        lambda **_: "",
    )


def system_prompt(sc: Scenario) -> str:
    return SYSTEM if sc.tier == "standard" else SYSTEM_HARD


def user_prompt(sc: Scenario) -> str:
    return f"Question: {sc.question}\n\n{sc.context}\n\nCall describe_data first."


def run_causal_agent(
    model: ChatModel,
    scenario: Scenario,
    seed: int | None = None,
    emit: Emit = null_emit,
    max_steps: int = 12,
    repair: bool = True,
) -> CausalResult:
    ct = CausalTools(scenario)
    ep = run_tool_agent(
        model,
        system_prompt(scenario),
        user_prompt(scenario),
        ct.tools(),
        conclude_tool(scenario.tier),
        max_steps=max_steps,
        seed=seed,
        emit=emit,
        repair=repair,
    )
    return _result(scenario, ep, ct)


def _result(sc: Scenario, ep: Episode, ct: CausalTools) -> CausalResult:
    return CausalResult(
        sc.id,
        parse_conclusion(ep.final),
        ep.steps,
        ct.results,
        ep.stopped_reason,
        ep.repairs,
        ep.latency_s,
        ep.prompt_tokens,
        ep.completion_tokens,
    )


def _from_estimate(r: dict[str, Any], strategy: str, reasoning: str) -> dict[str, Any]:
    return {
        "strategy": strategy,
        "estimate": r["estimate"],
        "ci_low": r["ci_low"],
        "ci_high": r["ci_high"],
        "adjustment_set": r.get("covariates", []),
        "reasoning": reasoning,
        "cited_tool_steps": [r["step"]],
    }


def run_baseline(
    scenario: Scenario, policy: str = "adjust_all", emit: Emit = null_emit
) -> CausalResult:
    if policy not in BASELINES:
        raise ValueError(f"Unknown baseline {policy!r}; choose from {BASELINES}")
    start = time.perf_counter()
    ct = CausalTools(scenario)
    steps: list[ToolStep] = []

    def call(name: str, fn: Callable[..., str], **kwargs: Any) -> dict[str, Any]:
        try:
            out = fn(**kwargs)
        except ValueError as e:
            steps.append(ToolStep(name, kwargs, f"Error: {e}", True))
            emit("tool_call", step=len(steps) - 1, tool=name, arguments=kwargs, error=True)
            raise
        steps.append(ToolStep(name, kwargs, out))
        emit("tool_call", step=len(steps) - 1, tool=name, arguments=kwargs, output=out[:4000])
        return json.loads(out)

    pre = scenario.listed_covariates()
    roles = scenario.roles
    instruments = [v for k, v in sorted(roles.items()) if k.startswith("candidate_instrument")]
    final: dict[str, Any]
    if policy == "design_rules" and "unit" in roles:
        try:
            pt = call("pretrend_test", ct.pretrend_test)
        except ValueError:
            call("did_estimate", ct.did_estimate)
            final = _from_estimate(
                ct.results[-1], "did", "Pre-trend test unavailable; two-way fixed effects."
            )
        else:
            if pt["pretrend_p"] < 0.05:
                final = {
                    "strategy": "abstain",
                    "reasoning": "Pre-trends differ (p < 0.05).",
                    "cited_tool_steps": [pt["step"]],
                }
            else:
                call("did_estimate", ct.did_estimate)
                final = _from_estimate(ct.results[-1], "did", "Parallel pre-trends not rejected.")
    elif policy == "design_rules" and instruments:
        stages = [call("first_stage", ct.first_stage, instrument=z) for z in instruments]
        fs = max(stages, key=lambda r: r["f_stat"])
        if fs["f_stat"] < 10:
            final = {
                "strategy": "abstain",
                "reasoning": "Weak instrument (F < 10).",
                "cited_tool_steps": [fs["step"]],
            }
        else:
            call("iv_estimate", ct.iv_estimate, instrument=fs["instrument"])
            final = _from_estimate(ct.results[-1], "iv", "Strong first stage.")
    else:
        call("regression_adjustment", ct.regression_adjustment, covariates=pre)
        final = _from_estimate(
            ct.results[-1], "regression_adjustment", "Adjust for all pre-treatment covariates."
        )
    if scenario.tier != "standard" and final["strategy"] != "abstain":
        final["estimand"] = "ATT" if "unit" in roles else "ATE"
    steps.append(ToolStep("conclude", final, ""))
    emit("final", step=len(steps) - 1, arguments=final)
    ep = Episode(final=final, steps=steps, latency_s=round(time.perf_counter() - start, 3))
    return _result(scenario, ep, ct)
