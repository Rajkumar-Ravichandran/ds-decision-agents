# Giskard (trend note)

[Giskard-AI/giskard-oss](https://github.com/Giskard-AI/giskard-oss) (~6k stars) targets **dynamic, multi-turn agent checks** and vulnerability scanning in v3.

## Portfolio twist: static PASS/FAIL without `pip install giskard`

The experimentation agent already exposes **simulator truth** (DeepEval export). `dsal.giskard_export` emits the same decisions as Giskard-shaped **test cases** with explicit `PASS` / `FAIL` check statuses — suitable for import scripts or side-by-side dashboards, not for running `giskard-scan` in CI.

| Giskard idea | ds-decision implementation |
|--------------|------------------------------|
| Agent test case | `build_test_case(...)` |
| Suite rollup | `build_suite`, `suite_pass_rate` |
| Check status | `task_completion`, `preregistration_tool_order` |

```python
from dsal.abtest.agent import rules_policy
from dsal.abtest.simulator import build_scenario, make_specs
from dsal.giskard_export import build_test_case, build_suite, suite_pass_rate

spec = make_specs(1, seed=0)[0]
scenario = build_scenario(spec)
run = rules_policy(scenario)
tool_names = [c["tool"] for c in run.calls if c["ok"]]
case = build_test_case(
    case_id=spec.id,
    task_input=scenario.brief.to_text(),
    final=run.final,
    truth=scenario.truth,
    tool_names=tool_names,
    ok_steps=run.ok_steps,
)
suite = build_suite(suite_id="offline-smoke", cases=[case])
assert suite_pass_rate(suite) == 1.0
```

Pair with [`DEEPEVAL.md`](DEEPEVAL.md) via `from_deepeval_golden`. Ledger: `github-portfolio/TREND_LEDGER.jsonl`.