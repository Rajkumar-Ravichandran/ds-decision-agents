# Portfolio eval stack (ds-decision-agents)

This repo grades **decision quality** on simulators (A/B, RCA, causal). Sibling repos grade **traces, context, and warehouse agents**.

| Repo | What it adds |
|------|----------------|
| [TraceBench](https://github.com/Rajkumar-Ravichandran/TraceBench) | Deterministic OTLP trace regression; context benchmarks with evidence gates ([PR #79](https://github.com/Rajkumar-Ravichandran/TraceBench/pull/79) log-dedupe trend) |
| [knowledge-graph-data-agent](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent) | KG-backed SQL agent; tool-output compression with required metric phrases ([PR #137](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent/pull/137)) |

## How they compose

1. **ds-decision-agents** — Did the agent pick the right ship/hold/abstain action with grounded stats?
2. **TraceBench** — If you export agent runs as OTLP JSON, did tool order or safety regress?
3. **KGA** — For analytics agents, did compressed tool output still contain the metric definitions needed to answer?

`decide` runs write `events.jsonl` under `~/.cache/ds-agent-lab/runs/<name>/`. OTLP export for TraceBench is not bundled here; use your runtime’s trace exporter when wiring production agents.

## Trend radar

Rising OSS in agent evals (SkillEvaluator, Headroom-style compression, DeepEval agentic metrics) is triaged in the improvement workspace `github-portfolio/TREND_LEDGER.jsonl`. Integrations land as measured twists, not token-savings claims.

**DeepEval (Dec 2025):** deterministic simulator goldens — see [`integrations/DEEPEVAL.md`](integrations/DEEPEVAL.md).

**Giskard v3 (Dec 2025):** a project-defined PASS/FAIL check format inspired by Giskard, with no direct schema compatibility claim — see [`integrations/GISKARD.md`](integrations/GISKARD.md).
