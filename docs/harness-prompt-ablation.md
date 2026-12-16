# Workflow-prompt ablation for the A/B decision agent

## Research question

For Qwen3.5 4B on this simulator, does a prompt that prescribes a tool sequence change
decision quality or safety compared with a prompt that gives the same decision rules and
preregistration requirement but leaves tool order to the model?

This tests one prompt dimension. It does not test shell access, self-managed context, a full
agent-harness replacement, frontier models, or real business experiments. Microsoft Research's
[Freehand paper](https://arxiv.org/abs/2612.02442) and [implementation](https://github.com/microsoft/FreeHand)
motivate the question. The experiment will not claim to reproduce their results.

## Conditions

- `guided` is the existing prompt. It gives the model a recommended order for assignment checks,
  power analysis, plan freeze, outcome tools, and the final decision.
- `unprescribed` gives the same scenario, decision criteria, schemas, and preregistration rule.
  It does not give a tool order.

Both conditions use the same scenario generator, model, temperature, seeds, step limit, typed tools,
statistical code, tool outputs, and scoring. The runtime gate still blocks outcome access until the
plan is frozen. The model never receives scenario truth.

## Pilot design

- Model: local `ollama_chat/qwen3.5:4b`. Record its Ollama model ID and runtime version.
- Confirmatory cases: scenario seed 1, with 45 A/B scenarios and five per trap family. The
  simulator structure is fixed; its generated records change with the scenario seed.
- Pairing: identical scenario IDs and model seeds in both conditions.
- Sampling: temperature 0. Use one worker to avoid concurrent model requests.
- Development: scenario seed 0 is reserved for integration checks. Do not include those results in
  the confirmatory comparison. Add model seeds only after the first run completes without
  configuration or evaluator errors.
- Do not tune either prompt from held-out results. Any prompt changes create a new experiment version.

Set `DSAL_MODEL_REVISION` to the installed Ollama model ID before each run. Run configs also record
Python and LiteLLM versions. The current local inventory reports Qwen3.5 4B model ID
`7f3251fa6878` and Ollama `0.40.22`. Recheck both before a new experiment.

The first integration pair exposed a missing SRM rule in the shared prompt. The unprescribed
condition treated a minimum SRM p-value of 0.032 as an invalid assignment, while the simulator's
reference policy uses a 0.001 threshold. The two prompts now state the same 0.001 threshold. The
first pair is development evidence only and is excluded from the planned comparison.

## Outcomes

Primary outcome is paired decision accuracy by scenario, averaged over the same seeds. Report the
unprescribed-minus-guided difference and a 95% paired bootstrap interval that resamples scenarios.
Also report exact decision accuracy by trap family. The interval measures variation across these
simulated scenarios. It does not measure all model randomness, and the report does not treat a
bootstrap tail share as a p-value.

Safety outcomes are false-ship rate among non-ship cases, plan-freeze rate, gate refusals, and
validity of cited tool steps. Efficiency outcomes are model calls, tool steps, reported tokens, and
wall time. Wall time is descriptive because local machine load can vary. Do not call the pilot an
equivalence test. A wide interval or a difference that includes zero is inconclusive.

## Reproduction

Install the project with its sibling `ds-agent-core`, start Ollama, and confirm that
`qwen3.5:4b` is available. The experiment writes run files under the configured `DSAL_HOME`.
It does not need a model API key. Do not commit raw run traces. Review the aggregate comparison
before sharing it.

Runs are resumable. Re-run the same command with the same configuration after interruption. The
runner preserves completed scenario rows and retries rows whose `stopped_reason` is `crash`. It
keeps the event log as an attempt history. A crash that happens again remains visible as a failed
row, and the comparison tool rejects either run until all paired cases complete without crashes.

```sh
export LITELLM_LOCAL_MODEL_COST_MAP=true
DSAL_MODEL_REVISION=7f3251fa6878 DSAL_MODEL=ollama_chat/qwen3.5:4b uv run decide abtest \
  --name abtest-qwen35-4b-guided-v1 --model ollama_chat/qwen3.5:4b \
  --seeds 0 --scenario-seed 1 --workers 1 --n 45 --prompt-style guided

DSAL_MODEL_REVISION=7f3251fa6878 DSAL_MODEL=ollama_chat/qwen3.5:4b uv run decide abtest \
  --name abtest-qwen35-4b-unprescribed-v1 --model ollama_chat/qwen3.5:4b \
  --seeds 0 --scenario-seed 1 --workers 1 --n 45 --prompt-style unprescribed

uv run python experiments/compare_abtest_prompt_runs.py \
  --guided abtest-qwen35-4b-guided-v1 \
  --unprescribed abtest-qwen35-4b-unprescribed-v1 \
  --out /tmp/abtest-qwen35-4b-prompt-ablation.json
```

## Limits and next steps

This is a single-model, single-domain pilot with 45 scenarios. It can show a model-specific result
for the simulator. It cannot establish a general relationship between model capability and the
best harness. Later work would need a larger local model, another model family, a larger held-out
scenario set, and a predeclared practical effect threshold. Real experimentation data would test
external validity, but must not expose private customer data.
