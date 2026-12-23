"""Grade RELAI-shaped discover audits for ship/hold/abstain review (no LLM).

TraceBench discover imports (SkillEvaluator, AutoFA, abstain rollups) emit audits
with findings and optional gate_status. ds-decision-agents uses this receipt to
say whether a release-shaped change should proceed to ship or needs human hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_HOLD_PRODUCERS = frozenset(
    {
        "tracebench.skillevaluator-discover-import",
    }
)


@dataclass(slots=True)
class DiscoverShipReceipt:
    decision: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    high_confidence_findings: int = 0


def grade_relai_discover_for_ship(audit: dict[str, Any]) -> DiscoverShipReceipt:
    if not isinstance(audit, dict):
        raise ValueError("audit must be a JSON object")
    producer = audit.get("producer")
    if not isinstance(producer, str) or not producer.strip():
        raise ValueError("audit producer must be a non-empty string")
    findings = audit.get("findings")
    if not isinstance(findings, list):
        raise ValueError("audit findings must be an array")
    gate = audit.get("gate_status", "unknown")
    high = sum(1 for item in findings if isinstance(item, dict) and item.get("confidence") == "high")

    reasons: list[str] = []
    decision = "ship"

    if producer in _HOLD_PRODUCERS and gate == "fail":
        decision = "hold"
        reasons.append("SkillEvaluator tier-1 gate failed on packaged skills")
    elif gate == "fail":
        decision = "hold"
        reasons.append(f"discover gate_status=fail ({producer})")
    elif high >= 2:
        decision = "abstain_review"
        reasons.append(f"{high} high-confidence discover findings require review")
    elif producer == "tracebench.autofa-discover-import" and findings:
        decision = "abstain_review"
        reasons.append("AutoFA-shaped failure cards present; review before ship")

    passed = decision == "ship"
    return DiscoverShipReceipt(
        decision=decision,
        passed=passed,
        reasons=reasons,
        high_confidence_findings=high,
    )