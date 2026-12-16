# Qwen3.5 4B prompt-ablation seed sensitivity

## Status

This protocol was recorded after the seed-0 results were available. The additional run is a
post-hoc sensitivity check. It is exploratory and does not replace the original report or create
an independent scenario sample.

## Question

Does the observed difference between guided and unprescribed workflow prompts change when the
model sampling seed changes, while the model revision and all 45 simulator scenarios remain
fixed?

## Frozen setup

- Model: local `ollama_chat/qwen3.5:4b`, Ollama model ID `7f3251fa6878`.
- Scenario seed: `1`, with all 45 existing scenarios.
- Model sampling seed: `1` in both prompt conditions.
- Temperature: `0`; one worker; 16 maximum agent steps.
- Conditions: the existing `guided` and `unprescribed` prompts. Do not edit either prompt.
- Scoring, tools, simulator, and runtime gate remain unchanged.
- Run both conditions with identical config values except `prompt_style` and run name.
- Keep traces under `/private/tmp/dsdecision-confirmatory-v3`. Do not commit raw traces.

The run names are `qwen35-4b-guided-sceneseed1-modelseed1-n45-v1` and
`qwen35-4b-unprescribed-sceneseed1-modelseed1-n45-v1`.

## Checks and reporting

Before interpreting the comparison, require 45 rows in each condition, no crashed rows, matching
scenario/model-seed pairs, matching simulator truth, and the pinned model revision. Use the strict
paired comparison tool. Report seed 1 separately from seed 0, including decision accuracy,
unprescribed-minus-guided difference and paired scenario-bootstrap interval, false-ship rate,
plan-freeze rate, citation validity, steps, token counts, and descriptive latency.

Do not pool the two model seeds into one interval. Do not treat the repeated scenarios as a new
independent scenario sample. A sign change or a material difference from the seed-0 estimate means
the prompt result is sensitive to model sampling. It does not authorize prompt tuning against these
held-out scenarios. One additional model seed cannot establish generality.

## Exploratory result, model seed 1

The strict paired comparison completed with 45 matched scenarios per condition and no crashes.
Guided accuracy was 88.9%; unprescribed accuracy was 91.1%. The unprescribed-minus-guided
difference was 2.2 percentage points, with a 95% paired scenario-bootstrap interval from -4.4 to
8.9 points. The interval includes zero. Both conditions had zero false ships among 40 non-ship
cases, 100% citation validity, and no gate refusals. Plan-freeze rates were 95.6% guided and 91.1%
unprescribed. Mean steps were 9.78 and 6.8. Mean total tokens were 15,089 and 16,455. Mean
latency was 61.6 and 51.9 seconds.

The seed-0 exploratory point estimate was 6.7 points, with one unprescribed false ship. The seed-1
estimate is smaller and has no false ships. This is evidence that safety counts and effect size can
vary across model seeds. Neither seed shows a reliable accuracy advantage because both intervals
include zero. Keep the seed results separate. Do not tune either prompt from these held-out results.
The machine-readable seed-1 aggregate is in
[`qwen35-4b-model-seed-1-comparison.json`](qwen35-4b-model-seed-1-comparison.json).

## Reproduction

With the local Qwen model available and Ollama running:

```sh
export DSAL_HOME=/private/tmp/dsdecision-confirmatory-v3
export LITELLM_LOCAL_MODEL_COST_MAP=true
export DSAL_MODEL_REVISION=7f3251fa6878
export DSAL_MODEL=ollama_chat/qwen3.5:4b

uv run decide abtest \
  --name qwen35-4b-guided-sceneseed1-modelseed1-n45-v1 \
  --model ollama_chat/qwen3.5:4b --seeds 1 --scenario-seed 1 \
  --workers 1 --n 45 --prompt-style guided

uv run decide abtest \
  --name qwen35-4b-unprescribed-sceneseed1-modelseed1-n45-v1 \
  --model ollama_chat/qwen3.5:4b --seeds 1 --scenario-seed 1 \
  --workers 1 --n 45 --prompt-style unprescribed

uv run python experiments/compare_abtest_prompt_runs.py \
  --guided qwen35-4b-guided-sceneseed1-modelseed1-n45-v1 \
  --unprescribed qwen35-4b-unprescribed-sceneseed1-modelseed1-n45-v1 \
  --out /private/tmp/dsdecision-confirmatory-v3/qwen35-4b-model-seed-1-comparison.json
```
