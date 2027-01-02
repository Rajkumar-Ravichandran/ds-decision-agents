# End-to-end workflow scorecard

The scorecard measures two separate outcomes in saved A/B, metric-investigation (RCA), and causal
agent runs:

1. **Workflow completion:** Did the run complete the required tool stages in the required order and
   produce a grounded final output?
2. **Decision grade:** Did the existing simulator grader accept the statistical decision or report?

End-to-end success requires both. This prevents a complete but wrong analysis from looking like a
successful task. The motivation is related to [DSAgentBench](https://arxiv.org/abs/2608.10366), which
argues for testing complete data-science workflows and deterministic output evaluation. This
scorecard covers this repository's local tool workflows. It does not implement or reproduce
DSAgentBench's desktop environment.

## Run it

Pass one or more completed run directories. The command reads `config.json` and `results.jsonl`.
It does not load prompts, reasoning, raw tool outputs, event logs, or source datasets into the
scorecard.

```bash
uv run decide workflow-scorecard \
  ~/.cache/ds-agent-lab/runs/abtest-run \
  ~/.cache/ds-agent-lab/runs/rca-run \
  ~/.cache/ds-agent-lab/runs/causal-run \
  --json-out reports/workflow-scorecard.json \
  --markdown-out reports/workflow-scorecard.md
```

The output contains aggregate rates and counts. It does not include scenario narratives or tool
arguments. The audit is read-only. It rejects malformed JSON, duplicate task/seed results, and a
torn final line. It does not truncate or repair run files.

## Stage rubric

The evaluator uses the `workflow_trace` field written by current run versions. Each entry records
only the step number, tool name, and whether the tool call succeeded.

| Agent | Required stages |
|---|---|
| A/B experimentation | Run SRM and power checks before freezing the plan; freeze one plan; run the primary analysis and guardrail analysis after the freeze; finish with a valid decision that cites successful tool output. |
| RCA | Run the overall change test first; run completeness checks for planted changes and data issues; check event context for expected or real changes; inspect attribution for real, unexpected, non-data issues; finish with a report. Stages that do not apply to the planted truth are not required. |
| Causal inference | Describe the data first; use the estimator that matches the selected strategy, or make a cited abstention; finish with a grounded conclusion. |

Failed tool calls do not satisfy a stage. A later successful retry can satisfy it, except for the
required first call in RCA and causal workflows: that first attempted call must also be the required
tool and must succeed. The rubric uses the known simulator truth to decide which RCA follow-up stages
apply. It does not grade open-ended analysis on real data.

## Read the measures

- **Artifact coverage** is observed task/seed rows divided by the configured task/seed count. An
  incomplete run remains marked incomplete.
- **Workflow completion** is the share of rows with a workflow trace that pass every required
  stage.
- **Decision grader pass** is the share of observed rows accepted by the existing deterministic
  grader. RCA uses exact report match. A/B and causal evaluation use their documented acceptable
  outcomes.
- **End-to-end success** is the share of traced rows that pass both the workflow rubric and the
  decision grader.
- **Workflow trace coverage** shows how many configured rows have the evidence needed for the
  completion measure. Older run files can still provide a decision-grade rate, but the scorecard
  reports workflow completion as unavailable for rows without a trace.

These rates use task rows as the unit. Repeated model seeds therefore count as separate run
observations. Do not treat the rate as a confidence interval or as a result on real business data.
The report shows the model, task count, scenario seed, model seeds, and source fingerprint for each
run. It reports runs independently; it does not calculate paired model differences. Match the
design fields before interpreting differences between runs.

## Limits

This scorecard tests the local tool-agent workflows and simulator artifacts in this repository. It
does not test desktop control, notebook interaction, browser use, external data acquisition,
dependency setup, or real-world outcomes. Stage completion is a protocol measure, not proof that an
agent used good judgment. The decision grade is synthetic because the simulator defines the truth.

The scorecard does not repair or rewrite its inputs. Keep the original run directory and use a new
output path for each report.

## Compare two runs

Use `workflow-compare` to test a baseline and candidate on the same task and seed pairs:

```bash
uv run decide workflow-compare \
  examples/workflow-comparison-demo/baseline \
  examples/workflow-comparison-demo/candidate \
  --bootstrap-replicates 5000 \
  --bootstrap-seed 0 \
  --json-out /tmp/workflow-comparison.json \
  --markdown-out /tmp/workflow-comparison.md
```

The [example](../examples/workflow-comparison-demo/README.md) uses synthetic records. It checks
the local command path; it is not model performance evidence. Replace both example paths with your
own completed run directories to compare real model evaluations.

The comparison stops if either run is incomplete, has a missing workflow trace, or has a different
source fingerprint, task design, simulator truth, or task/seed set. Both runs must use the same
source fingerprint so the comparison does not mix code revisions. Model and prompt settings can
differ; the report records each model and design.

The report compares workflow completion, deterministic decision grade, and end-to-end success. It
also compares each required workflow stage. The bootstrap resamples task clusters. Repeated seeds
for one task are averaged first, so they do not count as independent tasks. The report gives a
paired percentile interval and a bootstrap share of non-positive differences. That share is not a
p-value. With fewer than ten task clusters, treat intervals as unstable. A stage that applies to
fewer than two task clusters has no interval.

The estimates describe this simulator and matched task set. They do not establish real-world
performance or causality. The command writes aggregate metrics only. It does not write task IDs,
truth records, prompts, reasoning, tool arguments, or raw tool output to its report.
