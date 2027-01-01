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
- Provenance: both run configs must contain the same SHA-256 source fingerprint. The comparison
  rejects runs made from different working-tree code. If the source changes between conditions,
  rerun both conditions with new run names before comparing them.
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
wall time. The comparison report now includes paired scenario-bootstrap intervals for plan-freeze
rate, gate refusals, citation validity, steps, latency, and total tokens. When a run has multiple
model seeds, it averages those seeds within each scenario before resampling scenarios. This keeps
the scenario as the independent bootstrap unit. Wall time remains descriptive because local
machine load can vary; its interval does not remove hardware or scheduling effects. Do not call the
pilot an equivalence test. A wide interval or a difference that includes zero is inconclusive.

## Reproduction

Install the project with its sibling `ds-agent-core`, start Ollama, and confirm that
`qwen3.5:4b` is available. The experiment writes run files under the configured `DSAL_HOME`.
It does not need a model API key. Do not commit raw run traces. Review the aggregate comparison
before sharing it.

Runs are resumable. Re-run the same command with the same configuration after interruption. The
runner preserves completed scenario rows and retries rows whose `stopped_reason` is `crash`. It
keeps the event log as an attempt history. A crash that happens again remains visible as a failed
row, and the comparison tool rejects either run until all paired cases complete without crashes.
The comparison also rejects missing, malformed, or unequal source fingerprints. The fingerprint
covers the working-tree agent package and dependency lockfiles, including the adjacent editable
`ds-agent-core` package when present. It does not identify remote model weights or provider-side
changes; record and match `model_revision` for the model artifact.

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

## Exploratory result, December 2026

The matched Qwen3.5 4B run used Ollama revision `7f3251fa6878`, Python 3.15.3, LiteLLM
1.113.5, scenario seed 1, one model seed, and 45 paired scenarios. The strict comparison
completed with 45 valid rows in each condition and no crashes. Unprescribed accuracy was 91.1%
versus 84.4% for guided. The unprescribed-minus-guided difference was 6.7 percentage points,
with a 95% paired scenario-bootstrap interval from -2.2 to 15.6 points. The interval includes
zero, so this run does not show a reliable accuracy improvement.

The unprescribed condition had one false ship among 40 non-ship cases. The guided condition had
none. Plan-freeze rates were 91.1% unprescribed and 95.6% guided. Both conditions had 100%
citation validity and no gate refusals. Mean steps were 7.0 unprescribed and 9.8 guided. Mean
latency was 53.2 seconds unprescribed and 68.0 seconds guided. Token counts were higher for the
unprescribed condition, at 16,428 versus 15,332 per decision.

These are exploratory results from one model seed and one simulated scenario set. They do not
support a general claim that either prompt is better. The raw traces are excluded from version
control. A machine-readable aggregate is stored in
[`qwen35-4b-prompt-ablation-v3.json`](qwen35-4b-prompt-ablation-v3.json).

## Limits and next steps

This is a single-model, single-domain pilot with 45 scenarios. It can show a model-specific result
for the simulator. It cannot establish a general relationship between model capability and the
best harness. Later work would need a larger local model, another model family, a larger held-out
scenario set, and a predeclared practical effect threshold. Real experimentation data would test
external validity, but must not expose private customer data.
