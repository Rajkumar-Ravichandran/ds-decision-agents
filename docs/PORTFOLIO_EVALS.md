# Portfolio eval stack (ds-decision-agents)

This repo grades **decision quality** on simulators (A/B, RCA, causal). Sibling repos grade **traces, context, and warehouse agents**.

| Repo | What it adds |
|------|----------------|
| [TraceBench](https://github.com/Rajkumar-Ravichandran/TraceBench) | OTLP/context/harness hub: [`integrations/PORTFOLIO_EVALS.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/PORTFOLIO_EVALS.md) |
| [knowledge-graph-data-agent](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent) | KG-backed SQL agent; tool-output compression with required metric phrases ([PR #137](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent/pull/137)) |

## How they compose

1. **ds-decision-agents** — Did the agent pick the right ship/hold/abstain action with grounded stats?
2. **TraceBench** — If you export agent runs as OTLP JSON, did tool order or safety regress?
3. **KGA** — For analytics agents, did compressed tool output still contain the metric definitions needed to answer?

`decide` runs write `events.jsonl` under `~/.cache/ds-agent-lab/runs/<name>/`. OTLP export for TraceBench is not bundled here; use your runtime’s trace exporter when wiring production agents.

## Trend radar

Rising OSS in agent evals (SkillEvaluator, Headroom-style compression, DeepEval, Roller harness collects, need graphs, agent-crop friction) is triaged in the improvement workspace `github-portfolio/TREND_LEDGER.jsonl`. Integrations land as measured twists, not token-savings claims.

**DeepEval (Dec 2025):** deterministic simulator goldens — see [`integrations/DEEPEVAL.md`](integrations/DEEPEVAL.md).

**Giskard v3 (Dec 2025):** PASS/FAIL check suites without `giskard` in CI — see [`integrations/GISKARD.md`](integrations/GISKARD.md).

**Abstain ↔ TraceBench evidence-ledgers:** [`eval/compose_abstain_discover_stack.py`](../../eval/compose_abstain_discover_stack.py) → `abstain-discover-import` → [`discover-ship-gate`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/DISCOVER_SHIP_COMPOSE.md) ([`ABSTAIN_COMPOSE.md`](integrations/ABSTAIN_COMPOSE.md)).

**RELAI ship receipt:** `dsal.relai_discover_ship_receipt` grades TraceBench discover audits for `ship` / `hold` / `abstain_review` — `scripts/verify_relai_discover_ship.py`.

**Harness discover (Dec 2025):** offline portable summaries on TraceBench — [`integrations/TRACE_DISCOVER_COMPOSE.md`](integrations/TRACE_DISCOVER_COMPOSE.md) (causal abstain + τ-bench, claw-eval, FrontierHarness, SanityHarness, RSI Eval, DataAgentBench, BrowseComp-Plus, SkillEvaluator, Verdict QA, ResolveLab, Tracely, TraceRecheck release manifest, Agent Eval Contract, Tool Eval Bench, Microsoft Waza skill eval, ZenML Kitaru session eval, Vercel agent-eval experiments, ParseBench 2 dimension rollup, Strands Evals case rollup, Roller bench_report unscored rollup, Microsoft ASSERT dimension-flag rollup, Waku release-gate rollup, Hindsight session-gate rollup, SafeLabs ASI rollup, ClawProBench scenario rollup, AgentDojo injection suite rollup, EvalView golden diff discover, Tencent AICGSecEval hybrid scan rollup, CyberPlayground memory/web judge rollups, SkillsBench skill-composition eval rollup, NeMo Gym repeat-aware eval rollup, AgentEnv bundle task verifier rollup). Sketch index: TraceBench [`examples/portable-discover/README.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/examples/portable-discover/README.md) (**73** importers including `resolvelab-discover-import`, `tracely-discover-import` [#200](https://github.com/Rajkumar-Ravichandran/TraceBench/pull/200), `evalview-discover-import`, `tracerecheck-discover-import`, `aec-discover-import`, `teb-discover-import`, `waza-discover-import`, `kitaru-discover-import`, `vercel-agent-eval-discover-import`, `parsebench-discover-import`, `strands-eval-discover-import`, `roller-bench-discover-import`, `assert-eval-discover-import`, `waku-gate-discover-import`; `hindsight-session-discover-import`; `safelabs-eval-discover-import`, `clawprobench-discover-import`; `aicgseceval-discover-import`; `cyberplayground-discover-import`; `cyberplayground-web-discover-import`; `skillsbench-discover-import`; `nemogym-discover-import`; `agentenv-discover-import`, `clawbench-discover-import`, `pandaprobe-discover-import`, `traceroot-discover-import`, `agentstrace-discover-import`, `agentrail-discover-import`, `noca-discover-import`, `harness2-discover-import`, `shannon-discover-import`, `websitebench-discover-import`, `ifixai-discover-import`, `mlebench-discover-import`, `verifiers-discover-import`, `giskard-discover-import`, `futureagi-discover-import, Langfuse trace scores `langfuse-discover-import, Opik experiment metrics `opik-discover-import`, `langwatch-discover-import`, `phoenix-discover-import`, `deepeval-discover-import`, `trulens-discover-import`; `acg-discover-import` [#150](https://github.com/Rajkumar-Ravichandran/TraceBench/pull/150); hub [`EVALVIEW_DISCOVER_COMPOSE.md`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/integrations/EVALVIEW_DISCOVER_COMPOSE.md); row builders on KGA, ds-decision, gemma, Credit-Card). Hub discover compose catalog: agent-evals-lab [`DISCOVER_COMPOSE_CATALOG.md`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/integrations/DISCOVER_COMPOSE_CATALOG.md) (**65** trend + **4** portfolio guides; **75** sketch manifest via `verify_discover_ship_sketches.py`). **Manifest case:** `ds-abstain-portable` — [`DISCOVER_SHIP_MANIFEST_INDEX.md`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/integrations/DISCOVER_SHIP_MANIFEST_INDEX.md); gate [`portfolio_goal_verify.sh`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/scripts/portfolio_goal_verify.sh). Agent context graph: [KGA ACG_DISCOVER_CI](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent/blob/main/docs/integrations/ACG_DISCOVER_CI.md). Harbor / Terminal-Bench path picker: [`TERMINAL_BENCH_COMPOSE`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/TERMINAL_BENCH_COMPOSE.md).

**AgentBus (Dec 2025):** multi-vendor gateway **USD caps** on frozen OTLP — TraceBench [`AGENTBUS.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/AGENTBUS.md) (`max_total_cost_usd`). Pair **simulator truth** from this repo with **cost ceilings** when your trace exporter sets `agentbus.cost.usd`; decision quality and spend are separate gates.

**NOCA (Dec 2025):** NVIDIA computer-use sandbox events → ATIF regression — TraceBench [`NOCA.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/NOCA.md). Use for **desktop/browser tool traces**; keep ship/hold/abstain scoring here on tabular simulators.
