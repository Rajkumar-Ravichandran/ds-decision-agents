# Abstain compose (decisions ↔ TraceBench evidence gates)

Causal and A/B simulators grade **ship / hold / abstain** with known truth. TraceBench [`EVIDENCE_LEDGERS`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/EVIDENCE_LEDGERS.md) uses the same discipline on GUI trajectories: **false success** when the agent answers instead of abstaining.

## Offline abstain gate report

From causal evaluation rows (`abstained`, `should_abstain` booleans per scenario):

```python
from dsal.abstain_portfolio_export import build_abstain_gate_report

report = build_abstain_gate_report(rows, report_id="causal-run-001")
assert report["gate"]["status"] == "pass"  # false_successes == 0
```

| ds-decision-agents | TraceBench |
|--------------------|------------|
| `should_abstain` + not `abstained` | `false_successes` on evidence-ledgers scorer |
| `abstention_recall` in `summarize()` | `abstention_recall` field on export report |
| Simulator SCM truth | Synthetic GUI ledger labels |

Compose: run causal simulators first for identification discipline; stack OTLP/context/harness gates from [`integrations/PORTFOLIO_EVALS`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/PORTFOLIO_EVALS.md).

Ledger: improvement workspace `github-portfolio/TREND_LEDGER.jsonl`.