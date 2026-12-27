# Abstain compose (decisions ↔ TraceBench evidence gates)

Causal and A/B simulators grade **ship / hold / abstain** with known truth. TraceBench [`EVIDENCE_LEDGERS`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/EVIDENCE_LEDGERS.md) uses the same discipline on GUI trajectories: **false success** when the agent answers instead of abstaining.

## TraceBench discover rollup

Per-case rows → portable JSON → `abstain-discover-import` ([TraceBench `ABSTAIN_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/ABSTAIN_DISCOVER.md)):

```bash
python3 eval/build_abstain_discover_summary.py \
  --run-id ds-abstain-offline \
  --rows examples/abstain/case-rows-sketch.json \
  --out /tmp/abstain-portable.json
tracebench abstain-discover-import /tmp/abstain-portable.json --json-out /tmp/abstain-discover.json
```

### End-to-end compose (TraceBench sibling)

```bash
python eval/compose_abstain_discover_stack.py \
  --rows examples/abstain/case-rows-sketch.json \
  --run-id ds-abstain-sketch \
  --out-dir output/abstain-compose \
  --tracebench-import
```

Checked-in sketch has one false success → **hold** on [`discover-ship-gate`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/DISCOVER_SHIP_COMPOSE.md). Hub manifest case **`ds-abstain-portable`** ([`discover_ship_sketch_manifest.json`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/data/fixtures/discover_ship_sketch_manifest.json), sketch `examples/abstain/summary-sketch.json`). Portfolio hub gate: [`portfolio_goal_verify.sh`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/scripts/portfolio_goal_verify.sh).

Run local verification with `uv run pytest -q` and the `decide` commands in the README. This repository has no hosted workflows.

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

| ChartScope | gemma-chart-reliability-benchmark |
|------------|-----------------------------------|
| Unanswerable chart controls | `chartscope.abstain_portfolio_export` on scored rows |
| Gate field | `false_successes` (same as decisions + ledgers) |

## Compose order (portfolio)

1. Causal simulators here (`abstain_portfolio_export`).
2. Warehouse context — KGA → TraceBench `context-benchmark`.
3. ChartScope before trusting agent chart copy.
4. GUI ledgers — `evidence-ledger-score`.
5. Discover — [`PORTFOLIO_RELAI_STACK`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/PORTFOLIO_RELAI_STACK.md) ([`TRACE_DISCOVER_COMPOSE.md`](TRACE_DISCOVER_COMPOSE.md) in this repo).

Hub: `github-portfolio/ABSTAIN_GATE_COMPOSE.md`.

Compose: run causal simulators first for identification discipline; stack OTLP/context/harness gates from [`integrations/PORTFOLIO_EVALS`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/PORTFOLIO_EVALS.md).

Ledger: improvement workspace `github-portfolio/TREND_LEDGER.jsonl`.
