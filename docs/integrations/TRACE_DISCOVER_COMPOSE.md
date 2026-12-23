# Trace + discover compose (decisions ↔ TraceBench)

When an agent influences **ship / hold / abstain**, decision simulators here supply **ground truth**. TraceBench supplies **trace, context, and offline discover** gates on the same evidence discipline (no LLM judges in CI).

## Order (portfolio)

1. **Causal / A/B simulators** — `abstain_portfolio_export` when scenarios are not identifiable ([`ABSTAIN_COMPOSE.md`](ABSTAIN_COMPOSE.md)); discover rollup via `build_abstain_discover_summary.py` → `abstain-discover-import` ([`ABSTAIN_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/ABSTAIN_DISCOVER.md)).
2. **Tool-output context** — KGA export → TraceBench `context-benchmark` (required evidence recall).
3. **MCP tool tasks** — MCPMark Verified portable summary → `mcpmark-discover-import` ([`MCPMARK.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/MCPMARK.md)); set `mcpmark_verified=true`; KGA [`build_mcpmark_discover_summary.py`](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent/blob/main/eval/build_mcpmark_discover_summary.py).
4. **Tool–user policy sims** — Portable τ-bench summaries → `tau2-discover-import` ([TraceBench `TAU2_BENCH.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/TAU2_BENCH.md)).
5. **Harness / sandbox tasks** — Terminal-Bench path picker: TraceBench [`TERMINAL_BENCH_COMPOSE.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/TERMINAL_BENCH_COMPOSE.md). Harbor run → `harbor-run-discover-import`; RSI Eval → `rsi-eval-discover-import` ([`RSI_EVAL.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/RSI_EVAL.md)); paired A/B via `harness-import-harbor-paired` ([`HARBOR_RUN_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/HARBOR_RUN_DISCOVER.md)).
6. **Enterprise data-agent SQL** — DataAgentBench `validate.py` rollup → `dab-discover-import` ([`DAB_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/DAB_DISCOVER.md)); pairs KGA `context-benchmark` on tool-output retention.
7. **Fixed-corpus deep research** — BrowseComp-Plus offline judge aggregate → `browsecomp-discover-import` ([`BROWSECOMP_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/BROWSECOMP_DISCOVER.md)); `retriever_label` pins factorial comparisons; no-retrieval “correct” rows pair abstain / evidence-ledgers.
8. **Skill static gates** — SkillEvaluator tier-1 rollup → `skillevaluator-discover-import` ([`SKILLEVALUATOR_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/SKILLEVALUATOR_DISCOVER.md)); KGA runs `skillevaluator validate` in CI and `compose_tier1_discover_stack.py` on main ([`AUTOFA_COMPOSE`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/AUTOFA_COMPOSE.md) when tier-1 fails).
9. **Ship receipt** — `dsal.relai_discover_ship_receipt.grade_relai_discover_for_ship` maps RELAI discover audits to `ship` / `hold` / `abstain_review` ([`scripts/verify_relai_discover_ship.py`](../../scripts/verify_relai_discover_ship.py)).
10. **Pass^3 robustness** — Portable claw-eval summaries → `claw-eval-discover-import` ([`CLAW_EVAL.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/CLAW_EVAL.md)); pairs with `harness-benchmark` `pass_cubed`.
11. **FrontierHarness configs** — Portable task summaries → `frontier-harness-discover-import` ([`FRONTIER_HARNESS.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/FRONTIER_HARNESS.md)).
12. **SanityHarness weighted eval** — Portable `summary.json` → `sanityharness-discover-import` ([`SANITYHARNESS.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/SANITYHARNESS.md)); integrity violations are high-confidence discover rows.
13. **Verdict QA rollups** — Portable open-finding summary → `verdict-discover-import` ([`VERDICT.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/VERDICT.md)); pairs SWE pytest/a11y gates before ship decisions.
14. **Tool-desk side effects** — ResolveLab portable episode grades → `resolvelab-discover-import` ([`RESOLVELAB_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/RESOLVELAB_DISCOVER.md)); `failure_category=false_success` rows pair causal **abstain** rollups (step 1) before trusting agent claims.
15. **CI regression gate manifests** — Tracely portable `/api/gate` JSON → `tracely-discover-import` ([`TRACELY_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/TRACELY_DISCOVER.md)); promoted-case **FAIL** rows pair **verdict** / harness-eval gates before merge.
16. **Golden diff eval cases** — EvalView portable diff rows → `evalview-discover-import` ([`EVALVIEW.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/EVALVIEW.md)); `TOOLS_CHANGED` / **REGRESSION** findings pair chart **abstain** and context gates before trusting UI or analytics claims.
17. **Discover drafts** — RELAI-shaped audits feed human discover → freeze → pin ([`PORTFOLIO_RELAI_STACK`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/PORTFOLIO_RELAI_STACK.md)).

Full import list: TraceBench [`PORTFOLIO_EVALS.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/PORTFOLIO_EVALS.md).

## Twist

τ-bench and Harbor runs need API keys and sandboxes outside this repo. TraceBench imports **portable JSON summaries** only: failed tasks become discover findings; causal rows still gate **false_success** on abstain.

Ledger: improvement workspace `github-portfolio/TREND_LEDGER.jsonl`. Hub: `github-portfolio/ABSTAIN_GATE_COMPOSE.md`.