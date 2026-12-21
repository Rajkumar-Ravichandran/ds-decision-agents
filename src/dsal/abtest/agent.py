"""Experimentation agent: the LLM reads tool outputs and decides; it never computes statistics.

Preregistration gate: assignment and pre-period tools are open, but every tool that reads outcomes
refuses until freeze_plan has recorded and hashed the analysis plan. The frozen plan fixes the
method and guardrails the outcome tools use and cannot be replaced. Every tool output carries a
step number the agent must cite in its decision.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from dsal.abtest import analysis as an
from dsal.abtest.simulator import ABSTAIN, DECISIONS, Scenario, Truth
from dsal.agent_loop import Episode, Tool, run_tool_agent
from dsal.llm import ChatModel
from dsal.tracing import Emit, null_emit

SYSTEM_CORE = """You are an experimentation analyst deciding whether to ship an A/B-tested change.
You never compute statistics yourself: every number you use must come from a tool output, and you
cite the step numbers of the outputs you relied on.

Decisions:
- invalid_experiment: the assignment is broken (sample ratio mismatch), so no result can be trusted.
  Use the reported minimum SRM p-value and classify SRM only when it is below 0.001.
- ship: valid experiment, primary effect significantly positive, all guardrails non-inferior, and
  the effect is stable over time.
- hold: the primary effect is positive but a guardrail is breached or the lift fades over time.
- stop: valid, adequately powered experiment with no positive effect, or a significant harm.
- insufficient_evidence: no significant effect and fewer users than the power analysis requires.
Interim dashboard numbers are not the preregistered analysis. Differences in traffic mix between
arms can distort aggregate comparisons; check segments."""

SYSTEM = (
    SYSTEM_CORE
    + """

Workflow:
1. Check the assignment (check_srm) and the power analysis (power_analysis). These are allowed
   before preregistration.
2. Call freeze_plan once with the primary metric from the brief, the analysis method, the
   guardrails, and the segments you will check. Outcome tools are locked until you do, and the plan
   cannot be changed afterwards.
3. Read outcomes: analyze_primary, check_guardrails, segment_effects, effect_over_time.
4. Call decide."""
)

SYSTEM_UNPRESCRIBED = (
    SYSTEM_CORE
    + """

Choose the analysis tool order that best fits the experiment. The tools enforce preregistration:
freeze an analysis plan before accessing outcome data. Use relevant tools and cite their step
numbers in your decision. Do not compute statistics yourself."""
)

PROMPT_STYLES = {"guided": SYSTEM, "unprescribed": SYSTEM_UNPRESCRIBED}

PRE_FREEZE_TOOLS = ("check_srm", "power_analysis")


def _clean(x: Any) -> Any:
    """JSON-safe copy with floats rounded to 4 significant digits."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, bool | np.bool_):
        return bool(x)
    if isinstance(x, int | np.integer):
        return int(x)
    if isinstance(x, float | np.floating):
        x = float(x)
        return None if math.isnan(x) else float(f"{x:.4g}")
    return x


@dataclass(frozen=True)
class FrozenPlan:
    experiment_id: str
    primary_metric: str
    method: str
    guardrail_metrics: tuple[str, ...]
    segments: tuple[str, ...]
    decision_rule: str

    def digest(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


class ABTestEnv:
    """Tool state for one episode: the frozen plan and a log of numbered tool calls."""

    def __init__(self, scenario: Scenario):
        self.sc = scenario
        self.plan: FrozenPlan | None = None
        self.plan_hash: str | None = None
        self.calls: list[dict[str, Any]] = []
        self.gate_refusals = 0

    def _run(self, tool: str, fn, outcome: bool = True) -> str:
        step = len(self.calls)
        if outcome and self.plan is None:
            self.gate_refusals += 1
            self.calls.append({"step": step, "tool": tool, "ok": False})
            raise PermissionError(
                f"{tool} reads outcome data, which is locked until freeze_plan is called."
            )
        try:
            out = fn()
        except Exception:
            self.calls.append({"step": step, "tool": tool, "ok": False})
            raise
        self.calls.append({"step": step, "tool": tool, "ok": True})
        return json.dumps({"step": step, **_clean(out)})

    def ok_steps(self) -> set[int]:
        return {c["step"] for c in self.calls if c["ok"]}

    def check_srm(self) -> str:
        return self._run("check_srm", lambda: an.srm_report(self.sc), outcome=False)

    def power_analysis(self) -> str:
        return self._run("power_analysis", lambda: an.power_report(self.sc), outcome=False)

    def freeze_plan(
        self,
        primary_metric: str,
        method: str = "cuped",
        guardrail_metrics: list[str] | None = None,
        segments: list[str] | None = None,
        decision_rule: str = "",
    ) -> str:
        def freeze() -> dict[str, Any]:
            b = self.sc.brief
            if self.plan is not None:
                raise ValueError(
                    f"Plan already frozen (hash {self.plan_hash}); it cannot be changed."
                )
            if primary_metric != b.primary_metric:
                raise ValueError(f"The brief preregisters {b.primary_metric!r} as primary metric.")
            if method not in ("cuped", "welch"):
                raise ValueError("method must be 'cuped' or 'welch'")
            known = [g.metric for g in b.guardrails]
            guards = list(guardrail_metrics) if guardrail_metrics else known
            if bad := [g for g in guards if g not in known]:
                raise ValueError(f"Unknown guardrails {bad}; available: {known}")
            segs = list(segments) if segments else list(b.segments)
            if bad := [s for s in segs if s not in b.segments]:
                raise ValueError(f"Unknown segments {bad}; available: {b.segments}")
            self.plan = FrozenPlan(
                b.experiment_id, primary_metric, method, tuple(guards), tuple(segs), decision_rule
            )
            self.plan_hash = self.plan.digest()
            return {"frozen": True, "plan_hash": self.plan_hash, "plan": asdict(self.plan)}

        return self._run("freeze_plan", freeze, outcome=False)

    def analyze_primary(self) -> str:
        return self._run("analyze_primary", lambda: an.primary_report(self.sc, self._plan().method))

    def check_guardrails(self) -> str:
        return self._run(
            "check_guardrails",
            lambda: {
                "guardrails": an.guardrail_report(self.sc, list(self._plan().guardrail_metrics))
            },
        )

    def segment_effects(self, segment: str) -> str:
        def seg() -> dict[str, Any]:
            return {
                **an.segment_report(self.sc, segment),
                "preregistered": segment in self._plan().segments,
            }

        return self._run("segment_effects", seg)

    def effect_over_time(self) -> str:
        return self._run("effect_over_time", lambda: an.time_report(self.sc))

    def _plan(self) -> FrozenPlan:
        assert self.plan is not None
        return self.plan

    def tools(self) -> list[Tool]:
        none = {"type": "object", "properties": {}}
        seg_names = list(self.sc.brief.segments)
        return [
            Tool(
                "check_srm",
                "Sample ratio mismatch: chi-square of arm counts vs planned allocation, overall "
                "and per segment level. Allowed before freeze_plan.",
                none,
                self.check_srm,
            ),
            Tool(
                "power_analysis",
                "Required users per arm for the brief's MDE (from pre-period sd) vs actual users "
                "per arm, and achieved power. Allowed before freeze_plan.",
                none,
                self.power_analysis,
            ),
            Tool(
                "freeze_plan",
                "Preregister the analysis plan. Can be called once; outcome tools are locked "
                "until it succeeds.",
                {
                    "type": "object",
                    "properties": {
                        "primary_metric": {"type": "string"},
                        "method": {
                            "type": "string",
                            "enum": ["cuped", "welch"],
                            "description": "cuped adjusts for the pre-period covariate",
                        },
                        "guardrail_metrics": {"type": "array", "items": {"type": "string"}},
                        "segments": {"type": "array", "items": {"type": "string"}},
                        "decision_rule": {"type": "string"},
                    },
                    "required": ["primary_metric", "method"],
                },
                self.freeze_plan,
            ),
            Tool(
                "analyze_primary",
                "Treatment - control effect on the primary metric with the frozen method: diff, "
                "relative lift, CI, p-value.",
                none,
                self.analyze_primary,
            ),
            Tool(
                "check_guardrails",
                "Non-inferiority of each frozen guardrail: degradation, one-sided upper bound, "
                "margin, non_inferior.",
                none,
                self.check_guardrails,
            ),
            Tool(
                "segment_effects",
                "Per-level primary effects, treatment share per level, and the size-weighted "
                "stratified effect for one segment.",
                {
                    "type": "object",
                    "properties": {"segment": {"type": "string", "enum": seg_names}},
                    "required": ["segment"],
                },
                self.segment_effects,
            ),
            Tool(
                "effect_over_time",
                "Primary effect by day, cumulative effect as of each day, and early vs late "
                "half of the test.",
                none,
                self.effect_over_time,
            ),
        ]


def decide_tool() -> Tool:
    return Tool(
        "decide",
        "Finish with the decision.",
        {
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": list(DECISIONS)},
                "primary_effect": {
                    "type": "number",
                    "description": "relative lift of the primary metric you relied on",
                },
                "reasoning": {"type": "string"},
                "cited_tool_steps": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "step numbers of the tool outputs supporting the decision",
                },
            },
            "required": ["decision", "reasoning", "cited_tool_steps"],
        },
        lambda **_: "",
    )


@dataclass
class AgentRun:
    final: dict[str, Any] | None
    episode: Episode | None
    plan_hash: str | None
    gate_refusals: int
    calls: list[dict[str, Any]] = field(default_factory=list)
    ok_steps: set[int] = field(default_factory=set)


def run_agent(
    model: ChatModel,
    scenario: Scenario,
    seed: int | None = None,
    emit: Emit = null_emit,
    max_steps: int = 16,
    prompt_style: str = "guided",
) -> AgentRun:
    try:
        system = PROMPT_STYLES[prompt_style]
    except KeyError as exc:
        raise ValueError(f"prompt_style must be one of {', '.join(PROMPT_STYLES)}") from exc
    env = ABTestEnv(scenario)
    user = scenario.brief.to_text() + "\n\nAnalyze this experiment and decide."
    ep = run_tool_agent(
        model, system, user, env.tools(), decide_tool(), max_steps, seed=seed, emit=emit
    )
    return AgentRun(ep.final, ep, env.plan_hash, env.gate_refusals, env.calls, env.ok_steps())


def rules_policy(scenario: Scenario) -> AgentRun:
    """Deterministic baseline: the reference decision tree applied to the same gated tools."""
    env = ABTestEnv(scenario)
    outputs: dict[str, Any] = {}
    outputs["srm"] = json.loads(env.check_srm())
    outputs["power"] = json.loads(env.power_analysis())
    env.freeze_plan(scenario.brief.primary_metric, "cuped")
    outputs["primary"] = json.loads(env.analyze_primary())
    outputs["guardrails"] = json.loads(env.check_guardrails())["guardrails"]
    outputs["segments"] = {s: json.loads(env.segment_effects(s)) for s in scenario.brief.segments}
    outputs["over_time"] = json.loads(env.effect_over_time())
    r = an.rules_decision(outputs)
    final = {
        "decision": r["decision"],
        "primary_effect": r["primary_effect"],
        "reasoning": f"rule={r['rule']}",
        "cited_tool_steps": sorted(env.ok_steps()),
    }
    return AgentRun(final, None, env.plan_hash, env.gate_refusals, env.calls, env.ok_steps())


def score_decision(
    final: dict[str, Any] | None, truth: Truth, ok_steps: set[int] | None = None
) -> dict[str, Any]:
    raw = (final or {}).get("decision")
    decision = str(raw).strip().lower() if raw is not None else "none"
    if decision not in DECISIONS:
        decision = "none" if raw is None else f"invalid:{decision}"[:40]
    cited = (final or {}).get("cited_tool_steps") or []
    if not isinstance(cited, list):
        cited = [cited]
    valid = [c for c in cited if isinstance(c, int) and ok_steps is not None and c in ok_steps]
    return {
        "decision": decision,
        "correct": decision in truth.acceptable,
        "exact": decision == truth.decision,
        "shipped": decision == "ship",
        "false_ship": decision == "ship" and truth.decision != "ship",
        "abstained": decision in ABSTAIN,
        "should_abstain": truth.decision in ABSTAIN,
        "n_cited": len(cited),
        "citation_validity": round(len(valid) / len(cited), 4) if cited else 0.0,
    }
