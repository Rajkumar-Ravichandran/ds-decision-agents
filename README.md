# ds-decision-agents

Three agents where statistical judgment is the hard part, each graded against a simulator that knows
the true answer. The rule throughout: **the LLM never computes statistics.** It plans, chooses, and
explains; deterministic, tested code computes every number, and every claim must cite a tool output.

| Agent | Question it answers | Simulator traps |
|---|---|---|
| Experimentation (`abtest`) | Ship, hold, stop, insufficient evidence, or invalid experiment? | Sample ratio mismatch, underpowered tests, guardrail regressions, novelty effects, Simpson's paradox, peeking |
| Metric investigation (`rca`) | Is the change real, expected, or a data issue, and what caused it? | Mix shift vs. rate change, two simultaneous causes, expected seasonality, missing data loads, pure noise |
| Causal inference (`causal`) | Which identification strategy is valid, and what is the effect, or should it abstain? | Observed and unobserved confounding, parallel-trend violations, weak instruments, collider adjustment |

Guardrails built in: a preregistration gate (A/B outcome tools are locked until the analysis plan is
frozen and hashed), a deterministic critic that drops root-cause claims no tool output supports, and
grounding checks that an estimate was copied from the cited estimator call.

Built on the public [ds-agent-core](https://github.com/Rajkumar-Ravichandran/ds-agent-core) package.

## Setup

Requires Python 3.13–3.15 and `uv`.

Clone [`ds-agent-core`](https://github.com/Rajkumar-Ravichandran/ds-agent-core) next to this folder, then:

```bash
git clone https://github.com/Rajkumar-Ravichandran/ds-agent-core ../ds-agent-core
uv sync && uv run pytest -q          # offline tests, no model needed
ollama pull qwen3.5:9b               # or set DSAL_MODEL to any LiteLLM model
```

## Commands

| Command | What it does |
|---|---|
| `decide abtest --name RUN [--model rules]` | Experimentation agent over 45 scenarios (5 per trap family); `rules` runs the decision-tree reference |
| `decide rca --name RUN [--baseline] [--no-critic]` | Metric investigation over 40 scenarios; `--baseline` is significance test plus top contributor |
| `decide causal --name RUN [--model baseline:design_rules] [--tier hard]` | Causal agent over 40 scenarios; baselines `adjust_all` and `design_rules`; `--tier standard` (default, the original 40), `hard`, or `all` (use `--n 80`) |
| `decide practice-causal [--tier standard|hard] [--rounds 5]` | Interactive causal cases; call local tools, submit a conclusion, and receive deterministic scoring without a model or API key |
| `experiments/run_day2.sh` | All three agents with the local 9B model, one at a time |
| `decide report [RUN...]` | Markdown tables of runs ([docs/results/day2.md](docs/results/day2.md)) |

Each run writes `config.json`, `results.jsonl`, `events.jsonl` (every model and tool call), and
`summary.json` (metrics with item-bootstrap intervals) to `~/.cache/ds-agent-lab/runs/<name>/`.

## Baselines (no LLM)

| Agent | Baseline | Score |
|---|---|---|
| Experimentation | Reference decision tree | 45/45 (an upper bound: the scenarios were built around it) |
| Metric investigation | Significance test + top contributor | 57.5% exact match (95% CI 42.5-72.5); flags 55% of expected seasonal changes as incidents; finds 0 of 5 data issues |
| Metric investigation | Multi-cause: slices that stand out within their dimension (`--baseline --multi`) | 72.5% on 200 unseen scenarios; every two-cause case right (30/30, vs. 0/30) |
| Causal, hard tier | Regress on all candidate covariates | 5.0% (0.0-12.5) |
| Causal, hard tier | Design rules | 10.0% (2.5-20.0); the intended tool calls reach 40/40 |
| Causal | Regress on all pre-treatment covariates | 37.5% (22.5-52.5) |
| Causal | Hand-written design rules | 87.5% (77.5-97.5); misses only unobserved confounding, which is signalled in the narrative, not the data |

LLM results (Qwen3.5 9B): experimentation 82.2% with 0 false ships; causal 40/40; investigation 50.0% exact match, winning on data issues and expected seasonality where the baseline scores 0. Write-up: [docs/02-decision-agents.md](docs/02-decision-agents.md).

### Harness workflow ablation

The local A/B agent now supports a paired comparison of its prescribed tool sequence and a
model-selected tool sequence. Both conditions use the same decision policy, statistical tools,
preregistration gate, scenarios, and scorer. This tests workflow-order guidance only. It does not
reproduce shell access or model-managed context from Microsoft's [Freehand research](https://arxiv.org/abs/2612.02442).
See the [protocol](docs/harness-prompt-ablation.md) for pairing, limits, and local commands. The
development checks are excluded from the 45-case comparison. A separately predeclared
[model-seed sensitivity check](docs/qwen35-4b-seed-sensitivity-protocol.md) keeps its estimate
separate from the original seed-0 result. The [seed-1 aggregate](docs/qwen35-4b-model-seed-1-comparison.json)
shows a smaller accuracy difference, with a bootstrap interval that includes zero.

### Event-description injection check

RCA event tools return bounded categories, dates, expected metrics, and directions. They omit
free-text event descriptions from the model context. A paired local Qwen 3.5 4B smoke test checked
one expected-seasonality case with and without an instruction-like description. Both outputs matched
the simulator truth and kept the same decision fields. See the [protocol and limits](docs/rca-event-injection-smoke.md).

### Causal hard tier

Because the 9B model scored 40/40 on the standard causal tier, there is a second tier of 8 families (40 scenarios) where
the trap needs judgment: `ambiguous_narrative`, `competing_instruments`, `conditional_instrument`,
`pretrend_last_period`, `pretrend_subgroup`, `staggered_adoption`, `overlap_failure`,
`mediator_trap`. Hard scenarios list every candidate covariate instead of a pre-treatment list, describe
timing only in the data dictionary, and add tools (`instrument_diagnostics`, `staggered_did`,
`overlap_by_group`, plus subgroup and period restrictions). The standard tier's data, prompts and tool
schemas are unchanged, and a test pins a hash of them. Baselines on the hard tier: `adjust_all` 5.0% (2/40),
`design_rules` 10.0% (4/40); running the intended approach through the tools scores 40/40.

### Cluster-randomized experiments

`dsal.abtest.stats_tools.cluster_randomized_ttest` analyzes row-level outcomes when assignment
happens by site, classroom, region, or another cluster. It aggregates outcomes within each cluster,
then compares cluster means with Welch's t-test. The reported sample sizes count clusters, not
people. The estimand is the unweighted mean cluster effect. Use a different method when the target
is a person-weighted effect or when the design uses matched pairs or blocks. This function does not
replace cluster-aware sample-size planning or randomization checks.

```python
from dsal.abtest.stats_tools import cluster_randomized_ttest

result = cluster_randomized_ttest(
    data, outcome="conversion", cluster="store_id", treatment="variant"
)
```

## Layout

```
src/dsal/
  abtest/       simulator, stats tools, analysis layer, gated agent, evaluation
  rca/          scenario generator, decomposition tools, agent with critic, evaluation
  causal/       SCM simulator, estimators and diagnostics, agent, grounded scoring
  decide_cli.py the `decide` command
experiments/    run descriptions and the run queue
```
