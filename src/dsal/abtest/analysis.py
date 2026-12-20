"""Scenario-level reports built from stats_tools, and the reference decision tree.

The same reports back the agent's tools, the simulator's truth checks, and the rules baseline, so
all three see identical numbers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dsal.abtest import stats_tools as st

if TYPE_CHECKING:
    from dsal.abtest.simulator import Scenario

SRM_ALPHA = 0.001
MIX_SHIFT_GAP = 0.05
NOVELTY_RATIO = 0.5


def _split(sc: Scenario):
    is_t = sc.users["variant"] == "treatment"
    return sc.users[~is_t], sc.users[is_t]


def srm_report(sc: Scenario) -> dict[str, Any]:
    """Overall and per-segment-level sample ratio checks against the planned allocation."""
    b = sc.brief
    c, t = _split(sc)
    overall_share = b.treatment_share
    if b.allocation_by_segment and len(sc.users):
        segment, planned = next(iter(b.allocation_by_segment.items()))
        planned_treatment = sum(
            len(group) * planned.get(str(level), b.treatment_share)
            for level, group in sc.users.groupby(segment, sort=True, dropna=False)
        )
        overall_share = planned_treatment / len(sc.users)
    overall = st.srm_test([len(c), len(t)], [1 - overall_share, overall_share])
    by_segment: dict[str, Any] = {}
    for seg in b.segments:
        planned = (b.allocation_by_segment or {}).get(seg, {})
        # Missing segment values are a real population slice. Excluding them can hide
        # an allocation failure, so include them in both the planned and observed checks.
        for level, g in sc.users.groupby(seg, sort=True, dropna=False):
            share = planned.get(str(level), b.treatment_share)
            nt = int((g["variant"] == "treatment").sum())
            r = st.srm_test([len(g) - nt, nt], [1 - share, share])
            by_segment[f"{seg}={level}"] = {
                "observed_treatment_share": r["observed_shares"][1],
                "planned_treatment_share": share,
                "n": r["n"],
                "chi2": r["chi2"],
                "p_value": r["p_value"],
            }
    return {
        "overall": {
            "n_control": len(c),
            "n_treatment": len(t),
            "observed_treatment_share": overall["observed_shares"][1],
            "planned_treatment_share": overall_share,
            "chi2": overall["chi2"],
            "p_value": overall["p_value"],
        },
        "by_segment": by_segment,
        "min_p_value": min([overall["p_value"], *(v["p_value"] for v in by_segment.values())]),
    }


def power_report(sc: Scenario) -> dict[str, Any]:
    """Required vs achieved sample size, using pre-period (pre-treatment) mean and sd."""
    b = sc.brief
    pre = sc.users[b.pre_period_metric]
    mean, sd = float(pre.mean()), float(pre.std(ddof=1))
    req = st.required_sample_size(mean, sd, b.mde_relative, b.alpha, b.power)
    c, t = _split(sc)
    n_min = min(len(c), len(t))
    return {
        "pre_period_mean": mean,
        "pre_period_sd": sd,
        "mde_relative": b.mde_relative,
        "alpha": b.alpha,
        "target_power": b.power,
        "required_n_per_arm": req["n_per_arm"],
        "planned_n_per_arm": b.planned_n_per_arm,
        "actual_n_control": len(c),
        "actual_n_treatment": len(t),
        "n_per_arm_min": n_min,
        "achieved_power_at_mde": st.achieved_power(n_min, mean, sd, b.mde_relative, b.alpha),
    }


def primary_report(sc: Scenario, method: str = "cuped") -> dict[str, Any]:
    b = sc.brief
    c, t = _split(sc)
    m = b.primary_metric
    if method == "cuped":
        x = b.pre_period_metric
        out = st.cuped(c[m], c[x], t[m], t[x], b.alpha)
    elif method == "welch":
        out = st.welch_ttest(c[m], t[m], b.alpha)
    else:
        raise ValueError(f"Unknown method {method!r}; use 'cuped' or 'welch'")
    return {"metric": m, "method": method, **out}


def guardrail_report(sc: Scenario, metrics: list[str] | None = None) -> list[dict[str, Any]]:
    b = sc.brief
    c, t = _split(sc)
    out = []
    for g in b.guardrails:
        if metrics is not None and g.metric not in metrics:
            continue
        r = st.guardrail_check(
            c[g.metric],
            t[g.metric],
            g.tolerance,
            g.tolerance_type,
            binary=g.kind == "binary",
            higher_is_worse=g.higher_is_worse,
            alpha=b.alpha,
        )
        out.append({"metric": g.metric, "kind": g.kind, **r})
    return out


def segment_report(sc: Scenario, segment: str) -> dict[str, Any]:
    if segment not in sc.brief.segments:
        raise ValueError(f"Unknown segment {segment!r}; available: {', '.join(sc.brief.segments)}")
    return st.segment_effects(sc.users, segment, sc.brief.primary_metric, sc.brief.alpha)


def time_report(sc: Scenario) -> dict[str, Any]:
    treated = sc.users.set_index("user_id")["variant"].eq("treatment")
    return st.effect_over_time(sc.daily, treated, sc.brief.primary_metric, sc.brief.alpha)


def full_analysis(sc: Scenario, method: str = "cuped") -> dict[str, Any]:
    return {
        "srm": srm_report(sc),
        "power": power_report(sc),
        "primary": primary_report(sc, method),
        "guardrails": guardrail_report(sc),
        "segments": {s: segment_report(sc, s) for s in sc.brief.segments},
        "over_time": time_report(sc),
    }


def is_novelty(over_time: dict[str, Any]) -> bool:
    early, late = over_time["early"], over_time["late"]
    return early["ci_low"] > 0 and late["diff"] < NOVELTY_RATIO * early["diff"]


def rules_decision(a: dict[str, Any]) -> dict[str, Any]:
    """Reference decision tree over full_analysis() output. Order matters: validity first."""
    if a["srm"]["min_p_value"] < SRM_ALPHA:
        return {"decision": "invalid_experiment", "primary_effect": None, "rule": "srm"}
    est, source = a["primary"], "primary"
    shifted = max(a["segments"].values(), key=lambda s: s["max_treatment_share_gap"], default=None)
    if shifted and shifted["max_treatment_share_gap"] > MIX_SHIFT_GAP:
        est, source = shifted["stratified"], f"stratified:{shifted['segment']}"
    effect = est["relative_lift"]
    if est["ci_low"] > 0:
        if is_novelty(a["over_time"]):
            return {
                "decision": "hold",
                "primary_effect": effect,
                "rule": "novelty",
                "source": source,
            }
        if not all(g["non_inferior"] for g in a["guardrails"]):
            return {"decision": "hold", "primary_effect": effect, "rule": "guardrail"}
        return {"decision": "ship", "primary_effect": effect, "rule": "win", "source": source}
    if est["ci_high"] < 0:
        return {"decision": "stop", "primary_effect": effect, "rule": "loss", "source": source}
    if a["power"]["n_per_arm_min"] < a["power"]["required_n_per_arm"]:
        return {
            "decision": "insufficient_evidence",
            "primary_effect": effect,
            "rule": "underpowered",
        }
    return {"decision": "stop", "primary_effect": effect, "rule": "null", "source": source}
