# DeepEval (trend note)

[confident-ai/deepeval](https://github.com/confident-ai/deepeval) (v3.9+, Dec 2025) added first-class **agentic** metrics: task completion, tool correctness, argument correctness, step efficiency, plan adherence, and plan quality. Most default to LLM-as-judge.

## Fit for this portfolio

| Repo | Twist |
|------|--------|
| **ds-decision-agents** | Simulator-known truth replaces LLM judges for ship/hold/stop on A/B runs |
| **TraceBench** | OTLP / context evidence gates for production traces |
| **KGA** | Warehouse metric phrases in compressed tool output |

## Offline export (no API keys)

`dsal.deepeval_export` builds goldens from `rules_policy` runs or from `events.jsonl`:

```python
from dsal.abtest.agent import rules_policy
from dsal.abtest.simulator import build_scenario, make_specs
from dsal.deepeval_export import build_golden, gate_passes

scenario = build_scenario(make_specs(1, seed=0)[0])
run = rules_policy(scenario)
golden = build_golden(
    case_id="demo",
    task_input=scenario.brief.to_text(),
    final=run.final,
    truth=scenario.truth,
    tool_names=[c["tool"] for c in run.calls if c["ok"]],
    ok_steps=run.ok_steps,
)
assert gate_passes(golden)
```

Optional live DeepEval (install separately):

```bash
pip install deepeval
```

Map `golden["input"]` / `actual_output` / `expected_output` into `LLMTestCase` when you want judge-based **step efficiency** on top of this deterministic layer.

## Twist vs upstream

DeepEval scores traces with models. We score **decision correctness against simulated ground truth** and **preregistration tool order** — the same contracts the experimentation agent enforces in code. Use DeepEval for open-ended dialogue; use ds-decision simulators + TraceBench for grounded stats and traces.

Ledger: `github-portfolio/TREND_LEDGER.jsonl` (deepeval entry after merge).