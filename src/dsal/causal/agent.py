"""Causal inference agent: the model chooses a strategy or abstains; deterministic code estimates.

Every tool result gets a step number and is recorded, so the evaluator can check that the numbers
in the conclusion were copied from a tool and that the cited steps exist. Two non-LLM baselines
use the same tools: `adjust_all` (regression on every pre-treatment covariate) and
`design_rules` (DiD or IV when the data has that shape, gated on the pre-trend test or first-stage
F, otherwise regression adjustment).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from dsal.agent_loop import Episode, Tool, ToolStep, run_tool_agent
from dsal.causal import estimators as est
from dsal.causal.simulator import STRATEGIES, Scenario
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
    "difference_in_differences": "did",
    "diff_in_diff": "did",
    "2sls": "iv",
    "two_sls": "iv",
    "instrumental_variables": "iv",
    "none": "abstain",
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
- Finish by calling conclude. When you abstain, omit estimate, ci_low and ci_high."""

_COVARIATES = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Column names to adjust for.",
}
_INSTRUMENT = {"type": "string", "description": "Column to use as the instrument."}

CONCLUDE_PARAMS = {
    "type": "object",
    "properties": {
        "strategy": {"type": "string", "enum": list(STRATEGIES)},
        "estimate": {"type": "number", "description": "Omit when abstaining."},
        "ci_low": {"type": "number", "description": "Omit when abstaining."},
        "ci_high": {"type": "number", "description": "Omit when abstaining."},
        "adjustment_set": {"type": "array", "items": {"type": "string"}},
        "reasoning": {"type": "string"},
        "cited_tool_steps": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["strategy", "reasoning", "cited_tool_steps"],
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
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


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
    return key if key in STRATEGIES else None


def parse_conclusion(args: dict[str, Any] | None) -> Conclusion | None:
    if args is None:
        return None
    return Conclusion(
        strategy=normalize_strategy(args.get("strategy")),
        estimate=_float(args.get("estimate")),
        ci_low=_float(args.get("ci_low")),
        ci_high=_float(args.get("ci_high")),
        adjustment_set=_str_list(args.get("adjustment_set")),
        reasoning=str(args.get("reasoning") or ""),
        cited_tool_steps=_int_list(args.get("cited_tool_steps")),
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

    def _covariates(self, covariates: Any) -> list[str]:
        covs = _str_list(covariates)
        roles = {v for k, v in self.sc.roles.items() if k != "candidate_instrument"}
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

    def _record(self, tool: str, payload: dict[str, Any], **meta: Any) -> str:
        step = len(self.results) + 1
        self.results.append({"step": step, "tool": tool, **meta})
        return json.dumps({"step": step, **payload}, default=str)

    def _estimate(self, tool: str, e: est.Estimate, covariates: list[str]) -> str:
        return self._record(
            tool,
            e.to_dict(),
            strategy=e.method,
            estimate=e.estimate,
            ci_low=e.ci_low,
            ci_high=e.ci_high,
            covariates=covariates,
        )

    def describe_data(self) -> str:
        return self._record("describe_data", {**self.sc.public(), "summary": _summary(self.sc)})

    def naive_difference(self) -> str:
        return self._estimate(
            "naive_difference", est.naive_difference(self.sc.data, self.t, self.y), []
        )

    def regression_adjustment(self, covariates: Any = None) -> str:
        covs = self._covariates(covariates)
        e = est.regression_adjustment(self.sc.data, self.t, self.y, covs)
        return self._estimate("regression_adjustment", e, covs)

    def ipw(self, covariates: Any = None) -> str:
        covs = self._covariates(covariates)
        return self._estimate("ipw", est.ipw(self.sc.data, self.t, self.y, covs), covs)

    def balance_check(self, covariates: Any = None) -> str:
        covs = self._covariates(covariates)
        return self._record("balance_check", est.overlap(self.sc.data, self.t, covs))

    def did_estimate(self) -> str:
        unit, time = self._panel()
        return self._estimate("did_estimate", est.did(self.sc.data, unit, time, self.t, self.y), [])

    def pretrend_test(self) -> str:
        unit, time = self._panel()
        es = est.event_study(self.sc.data, unit, time, self.t, self.y)
        return self._record("pretrend_test", es.to_dict())

    def first_stage(self, instrument: str = "", covariates: Any = None) -> str:
        covs = self._covariates(covariates)
        self._covariates([instrument])
        return self._record("first_stage", est.first_stage(self.sc.data, self.t, instrument, covs))

    def iv_estimate(self, instrument: str = "", covariates: Any = None) -> str:
        covs = self._covariates(covariates)
        self._covariates([instrument])
        e = est.two_sls(self.sc.data, self.t, self.y, instrument, covs)
        return self._estimate("iv_estimate", e, covs)

    def tools(self) -> list[Tool]:
        empty = {"type": "object", "properties": {}}
        covs = {"type": "object", "properties": {"covariates": _COVARIATES}}
        iv = {
            "type": "object",
            "properties": {"instrument": _INSTRUMENT, "covariates": _COVARIATES},
            "required": ["instrument"],
        }
        return [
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
                empty,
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
                empty,
                self.did_estimate,
            ),
            Tool(
                "pretrend_test",
                "Event-study coefficients by period and a joint test that pre-treatment "
                "coefficients are zero (parallel pre-trends).",
                empty,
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


def conclude_tool() -> Tool:
    return Tool(
        "conclude",
        "Finish with a strategy (or abstain), the estimate and 95% CI copied from a tool result, "
        "the adjustment set used, your reasoning, and the step numbers you relied on.",
        CONCLUDE_PARAMS,
        lambda **_: "",
    )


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
        SYSTEM,
        user_prompt(scenario),
        ct.tools(),
        conclude_tool(),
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
        out = fn(**kwargs)
        steps.append(ToolStep(name, kwargs, out))
        emit("tool_call", step=len(steps) - 1, tool=name, arguments=kwargs, output=out[:4000])
        return json.loads(out)

    pre = scenario.pre_treatment
    roles = scenario.roles
    final: dict[str, Any]
    if policy == "design_rules" and "unit" in roles:
        pt = call("pretrend_test", ct.pretrend_test)
        if pt["pretrend_p"] < 0.05:
            final = {
                "strategy": "abstain",
                "reasoning": "Pre-trends differ (p < 0.05).",
                "cited_tool_steps": [pt["step"]],
            }
        else:
            call("did_estimate", ct.did_estimate)
            final = _from_estimate(ct.results[-1], "did", "Parallel pre-trends not rejected.")
    elif policy == "design_rules" and "candidate_instrument" in roles:
        z = roles["candidate_instrument"]
        fs = call("first_stage", ct.first_stage, instrument=z)
        if fs["f_stat"] < 10:
            final = {
                "strategy": "abstain",
                "reasoning": "Weak instrument (F < 10).",
                "cited_tool_steps": [fs["step"]],
            }
        else:
            call("iv_estimate", ct.iv_estimate, instrument=z)
            final = _from_estimate(ct.results[-1], "iv", "Strong first stage.")
    else:
        call("regression_adjustment", ct.regression_adjustment, covariates=pre)
        final = _from_estimate(
            ct.results[-1], "regression_adjustment", "Adjust for all pre-treatment covariates."
        )
    steps.append(ToolStep("conclude", final, ""))
    emit("final", step=len(steps) - 1, arguments=final)
    ep = Episode(final=final, steps=steps, latency_s=round(time.perf_counter() - start, 3))
    return _result(scenario, ep, ct)
