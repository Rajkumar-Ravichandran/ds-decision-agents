### abtest

| run | scenarios | accuracy % | 95% CI | false-ship % | steps |
|---|---|---|---|---|---|
| abtest-qwen9b | 45 | 82.2 | 71.1-93.3 | 0.0 | 10.0 |
| abtest-baseline-rules | 45 | 100.0 | 100.0-100.0 | 0.0 | 10.0 |

### rca

| run | scenarios | exact match % | 95% CI | precision % | recall % | false incidents % |
|---|---|---|---|---|---|---|
| rca-qwen9b | 40 | 50.0 | 35.0-65.0 | 66.7 | 57.1 | 0.0 |
| rca-baseline | 40 | 57.5 | 42.5-72.5 | 82.9 | 82.9 | 54.5 |
| rca-baseline-multi | 40 | 72.5 | 57.5-85.0 | 83.3 | 100.0 | 54.5 |

### causal

| run | scenarios | accuracy % | 95% CI | abstention recall % | CI coverage % |
|---|---|---|---|---|---|
| causal-qwen9b | 40 | 100.0 | 100.0-100.0 | 100.0 | 100.0 |
| causal-baseline-adjust_all | 40 | 37.5 | 22.5-52.5 | 0.0 | 60.0 |
| causal-baseline-design_rules | 40 | 87.5 | 77.5-97.5 | 66.7 | 100.0 |
| causal-hard-baseline-adjust_all | 40 | 5.0 | 0.0-12.5 | 0.0 | 25.0 |
| causal-hard-baseline-design_rules | 40 | 10.0 | 2.5-20.0 | 50.0 | 17.9 |
