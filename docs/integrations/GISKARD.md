# Giskard (trend note)

[Giskard-AI/giskard-oss](https://github.com/Giskard-AI/giskard-oss) (~6k stars) targets **dynamic, multi-turn agent checks** and vulnerability scanning in v3.

## Portfolio twist: static checks without `pip install giskard`

The experimentation agent already exposes **simulator truth**. `dsal.giskard_export` emits a project-defined JSON format inspired by Giskard's `PASS` / `FAIL` check statuses. It is not a Giskard schema and is not directly accepted by a Giskard importer. An adapter is required before using it with Giskard. This integration does not run `giskard-scan` or add GitHub Actions.

| Giskard idea | ds-decision implementation |
|--------------|------------------------------|
| Agent test case | `build_test_case(...)` |
| Suite rollup | `build_suite`, `suite_pass_rate` |
| Check status | `task_completion`, `preregistration_tool_order`, `tool_execution` |

```python
from dsal.abtest.agent import rules_policy
from dsal.abtest.simulator import build_scenario, make_specs
from dsal.giskard_export import build_test_case, build_suite, suite_pass_rate

spec = make_specs(1, seed=0)[0]
scenario = build_scenario(spec)
run = rules_policy(scenario)
case = build_test_case(
    case_id=spec.id,
    task_input=scenario.brief.to_text(),
    final=run.final,
    truth=scenario.truth,
    tool_calls=run.calls,
    ok_steps=run.ok_steps,
)
suite = build_suite(suite_id="offline-smoke", cases=[case])
assert suite_pass_rate(suite) == 1.0
```

Pair with [`DEEPEVAL.md`](DEEPEVAL.md) via `from_deepeval_golden`. Ledger: `github-portfolio/TREND_LEDGER.jsonl`.
