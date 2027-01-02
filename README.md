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

See the [project changelog](CHANGELOG.md) for dated implementation updates.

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
| `decide abtest-plan --input examples/experiment-portfolio.json` | Schedule preregistered experiments against sample-size, engineering, audience, and concurrency limits |
| `decide abtest-cluster-plan --baseline-mean M --sd SD --mde-relative R --cluster-size N --icc ICC [--participant-retention Q]` | Plan a balanced cluster-mean t test and estimate enrollment totals for participant loss |
| `decide abtest-sequential-binary ...` | Check a binary outcome at one preplanned interim look with family-wise coverage across a fixed look budget |
| `decide rca --name RUN [--baseline] [--no-critic]` | Metric investigation over 40 scenarios; `--baseline` is significance test plus top contributor |
| `decide causal --name RUN [--model baseline:design_rules] [--tier hard]` | Causal agent over 40 scenarios; baselines `adjust_all` and `design_rules`; `--tier standard` (default, the original 40), `hard`, or `all` (use `--n 80`) |
| `decide practice-causal [--tier standard|hard] [--rounds 5] [--socratic]` | Interactive causal cases with deterministic scoring; `--socratic` adds one design-identification check before each tool exercise |
| `decide memory-calibration --input FILE [--out FILE]` | Score before/after belief confidence with Brier, log loss, ECE, expected update direction, and case-cluster bootstrap intervals |
| `decide seal-run --run-dir DIR` / `decide verify-run --run-dir DIR` | Record and check SHA-256 hashes for a completed run's standard artifacts |
| `decide workflow-scorecard RUN_DIR...` | Audit workflow-stage completion separately from simulator decision grades |
| `decide workflow-compare BASELINE CANDIDATE` | Compare complete, design-matched agent runs with paired task-cluster intervals |
| `experiments/run_day2.sh` | All three agents with the local 9B model, one at a time |
| `decide report [RUN...]` | Markdown tables of runs ([docs/results/day2.md](docs/results/day2.md)) |

For a binary metric, `abtest-sequential-binary` accepts arm success counts and sample sizes. It
returns a conservative risk-difference interval that remains valid across the declared number of
preplanned looks. See the [method, command, assumptions, and limits](docs/sequential-binary-monitoring.md).

Each run writes `config.json`, `results.jsonl`, `events.jsonl` (every model and tool call), and
`summary.json` (metrics with item-bootstrap intervals) to `~/.cache/ds-agent-lab/runs/<name>/`.

`decide workflow-scorecard RUN_DIR...` reads one or more saved runs and reports artifact coverage,
workflow-stage completion, simulator decision-grade rate, and end-to-end success. This separates a
finished workflow from a statistically correct result. The command writes only the requested
scorecard files; it does not change run artifacts. See the [stage rubric, denominator rules, and
limits](docs/end-to-end-workflow-scorecard.md).

`decide workflow-compare BASELINE CANDIDATE` compares workflow completion, simulator grade, and
end-to-end success. It requires complete runs with matching source fingerprints, task designs,
task/seed pairs, and simulator truth. It averages repeated model seeds within each task, then
bootstraps paired task clusters. Model and prompt settings can differ. See the same
[workflow evaluation guide](docs/end-to-end-workflow-scorecard.md) for the command and limits.

### Optional local MLflow export

Install the optional exporter with `uv sync --locked --group dev --extra mlflow`. Then call
`uv run decide mlflow-log RUN_NAME` to log a completed run to a local SQLite-backed MLflow store at
`~/.cache/ds-agent-lab/mlflow.db`. You can also call
`dsal.mlflow_export.log_runs_to_mlflow([...])` from Python. The exporter records scalar config
values, finite numeric summary metrics, the source fingerprint, and sanitized config and summary
artifacts. It omits free text from summary artifacts and never logs `events.jsonl` or
`results.jsonl`. A non-local tracking URI requires `--allow-remote` or `allow_remote=True`, because
it sends the selected metadata and artifacts to that service. On POSIX systems, the exporter creates
missing local database folders with owner-only access and sets existing or new database files to
owner read/write access. It rejects a database path that is a symbolic link. Other operating systems
use their inherited file permissions. On those systems, use a directory that has a user-only ACL.

`decide practice-causal --socratic` asks whether the scenario can identify a causal effect. It gives
a hint after the first miss, gives another evidence cue after the second miss, then asks one re-check
question before it reveals the design label. It shows the explanation after the re-check answer.
The session reports first-try learning checks separately from causal-practice scores. The check uses
synthetic scenarios and does not claim broad causal mastery. The mode is local, deterministic, and
does not call a model.

The repository also includes an [open-format agent skill](.agents/skills/ds-decision-analyst/SKILL.md)
that follows the [Agent Skills specification](https://agentskills.io/specification).
It routes practice and benchmark requests to the existing commands, uses deterministic baselines by
default, and keeps simulator results separate from claims about real data. Compatible coding agents
can load it as a project skill.

Causal evaluation also accepts an optional `identifiability_probability` per conclusion. Reports
score it against known simulator truth with Brier score, log loss, and a 10-bin reliability table.
This measures confidence in whether the design identifies the estimand. It does not measure
confidence in the estimate or claim calibration on real studies. See the [metric definition and
limits](docs/causal-identifiability-calibration.md).
The run config includes a SHA-256 source fingerprint for the working-tree Python package,
dependency lockfile, and adjacent editable `ds-agent-core` source when available. This lets you
check whether two runs used the same local code. It does not identify remote model weights or
provider-side changes. A run cannot resume after its source fingerprint changes. Older runs with
no fingerprint need a new run name so that results from unknown code versions are not combined.
Evaluation config and summary files use atomic replacement. On resume, the runner drops the final
JSONL row if it has no newline, even if its JSON text parses. A malformed newline-terminated row
stops the run with a clear error. Completed result rows are synced before the evaluator continues.

After a run completes, use `decide seal-run --run-dir ~/.cache/ds-agent-lab/runs/RUN` to write a
local `manifest.json` with the names, byte sizes, and SHA-256 hashes of its standard run artifacts.
Use `decide verify-run --run-dir ...` before you share or compare the run. The manifest contains no
artifact contents. A failed check reports file names and failure reasons only. The manifest is not
signed. It detects later changes against the saved manifest; it does not prove who created the
manifest, that the run was scientifically valid, or that model-provider behavior was unchanged.
Keep the run files local when they contain private data.

The [synthetic integrity example](examples/run-integrity-demo/) includes a sealed run. Check it
with `uv run decide verify-run --run-dir examples/run-integrity-demo`.

## Agent memory confidence evaluation

[Hindsight](https://github.com/hindsightai/hindsight) makes evolving belief confidence an explicit
part of agent memory. This offline evaluator scores whether those supplied probabilities match
labelled truth and whether they change in the expected direction after evidence. It reports proper
scores, fixed-bin calibration error, and case-cluster bootstrap intervals. It does not run or verify
a live memory system, and it does not decide whether evidence supports a claim. See the [input
schema, metrics, study design, and limits](docs/memory-confidence-evaluation.md).

```bash
uv run decide memory-calibration \
  --input examples/memory-confidence-eval.jsonl \
  --bootstrap-replicates 1000 --seed 20261220 \
  --out output/memory-confidence.json
```

The included rows are synthetic CLI examples. They are not product results.

## Baselines (no LLM)

| Agent | Baseline | Score |
|---|---|---|
| Experimentation | Reference decision tree | 45/45 (an upper bound: the scenarios were built around it) |
| Metric investigation | Significance test + top contributor | 57.5% exact match (95% CI 42.5-72.5); flags 55% of expected seasonal changes as incidents; finds 0 of 5 data issues |
| Metric investigation | Multi-cause: slices that stand out within their dimension (`--baseline --multi`) | 72.0% (95% CI 65.5-78.0) on 200 scenarios; every two-cause case right (29/29, vs. 0/29) |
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

`overlap_by_group` reports raw propensity ranges and, for each segment, treated and control
effective sample sizes, clipped weight pressure, and the share of propensities changed by clipping.
Use these as support diagnostics. They do not prove positivity or identify an effect. See the
[interpretation and limits](docs/causal-overlap-by-group.md).

For staggered rollouts where every unit eventually receives treatment, call
`staggered_did(comparison_group="not_yet_treated")`. Each group-time cell uses units that remain
untreated in that period. The result covers supported treated unit-periods only. It reports cells
without enough controls and uses unit-level standard errors that account for control reuse. Use
the default `never_treated` option when never-treated controls are available and the full treated
period range is required.

The hard tier also includes a local partial-R² sensitivity tool for linear OLS estimates. It reports
the equal-strength omitted-confounder thresholds that would reduce an estimate to zero or remove
statistical significance, with observed-covariate benchmarks. It uses classical OLS standard errors
and does not establish causal identification. See the [method, use, and limits](docs/causal-ovb-sensitivity.md).

### Power-aware experiment portfolio planning

The offline `decide abtest-plan` command uses existing A/B sample-size calculations to schedule
preregistered proposals under weekly engineering, audience, conflict-group, and concurrency limits.
It maximizes user-supplied priority points. It does not estimate business impact or correct
multiple-testing risk. See the [input format, assumptions, and limits](docs/experiment-portfolio-planning.md).

### Cluster-randomized experiments

`dsal.abtest.stats_tools.cluster_randomized_ttest` analyzes row-level outcomes when assignment
happens by site, classroom, region, or another cluster. It aggregates outcomes within each cluster,
then compares cluster means with Welch's t-test. The reported sample sizes count clusters, not
people. The estimand is the unweighted mean cluster effect. This t-test does not support a
participant-weighted estimand, matched pairs, or blocked designs. Use
`decide abtest-cluster-plan` to plan equal-size clusters for this same unweighted cluster-mean
estimand. The planner does not replace randomization checks. See the [method, example, and
assumptions](docs/cluster-randomized-power-planning.md).

For unequal cluster sizes, `complete_randomization_test` also supports
`estimand="participant_average"`. It uses a Horvitz-Thompson statistic with the treatment
probability implied by the fixed treated-cluster count. For blocked assignment, it uses each
block's probability. This estimates the participant-average effect without treating participants
as independent assignment units. The exact p-value still tests the sharp null of no effect for any
participant. It does not provide a confidence interval or test only a zero average effect. See the
[estimand, formula, example, and limits](docs/cluster-randomization-inference.md).

For independent Bernoulli cluster assignment with known probabilities, `cluster_standardized_mean_difference`
adds model-robust residual correction to an additive cluster-mean OLS model. Select the equal-cluster
or row-weighted target with `estimand="cluster_average"` or `"individual_average"`. It reports a
delete-one-cluster jackknife t interval. For an individual-average effect, pass a fixed pre-treatment
cluster population size with `cluster_weight="column_name"` when observed row counts do not define
the target. Without that argument, the estimator uses observed row counts. A fixed weight does not
correct participant selection or missing outcomes. Use it only when assignment probabilities are
known from the design. Its interval is approximate and can be unreliable with few clusters. The
implementation does not support blocked or fixed-count assignment. See the [formula, example,
assumptions, and simulation](docs/model-robust-cluster-standardization.md).

For a small independent Bernoulli cluster trial, `bernoulli_cluster_randomization_test` enumerates
all assignments and weights each allocation by its known design probability. It uses a
cluster-size-weighted Horvitz-Thompson contrast, which remains defined when an allocation has no
treated or no control clusters. It tests only the sharp null of one constant additive effect across
clusters; its exact test statistic is centered on the candidate effect. It does not test a
heterogeneous average-effect null. Blocked or dependent assignment is not supported. See the
[formula, worked example, and limits](docs/bernoulli-cluster-randomization.md).

When the ICC or cluster size is uncertain, use `decide abtest-cluster-sensitivity` to compare a
bounded grid of assumptions. It reports required clusters and participants for each scenario. It
does not select an ICC or account for unequal cluster sizes.

For a small, completely randomized two-arm design, `complete_randomization_test` enumerates all
assignments with the observed treated-cluster count. For a blocked design, pass the block column;
the test preserves each block's treated-cluster count and weights block differences by cluster
count. Both modes report an exact Fisher p-value for the sharp null of zero effect in every
cluster. This does not test only a zero average effect and does not support paired or rerandomized
designs. Choose `estimand="participant_average"` for the size-weighted Horvitz-Thompson statistic.
The default remains the unweighted cluster-average statistic. It stops if the assignment count
exceeds the configured enumeration limit.

```python
from dsal.abtest.stats_tools import cluster_randomized_ttest

result = cluster_randomized_ttest(
    data, outcome="conversion", cluster="store_id", treatment="variant"
)
```

Use exact randomization inference when the assignment mechanism supports it:

```python
from dsal.abtest.stats_tools import complete_randomization_test

result = complete_randomization_test(
    data, outcome="conversion", cluster="store_id", treatment="variant"
)

# For a completely randomized design within regions:
result = complete_randomization_test(
    data,
    outcome="conversion",
    cluster="store_id",
    treatment="variant",
    block="region",
)
```


The hard tier also provides `aipw`, a five-fold, stratified cross-fitted augmented inverse-propensity
weighted ATE estimator. It fits a logistic propensity model and separate linear outcome models by
treatment arm, then uses the augmented score for the estimate and influence-function interval. This
uses the orthogonal-score and cross-fitting approach described in [double/debiased machine learning
for treatment effects](https://doi.org/10.1257/aer.p20171038). Under unconfoundedness and adequate
overlap, it is consistent if the propensity model is correct or both outcome models are correct.
Cross-fitting prevents each row from fitting the nuisance predictions used for its own score. It
does not address unmeasured confounding, lack of positivity, or misspecification of both model
types. The default propensity clip can invalidate the correct-propensity condition when it
truncates true scores, so inspect `share_clipped_propensity` and the effective sample size
diagnostics. The current implementation uses linear nuisance models. Tests cover recovery when
either one of the two model types is misspecified. No benchmark performance result is claimed for
an LLM using this tool. The [reproducible 100-replicate simulation](docs/evaluations/aipw-crossfit-20261217/aipw-simulation.md)
reports conditional coverage, estimator success, usable coverage, and weight diagnostics. It adds
finite-sample poor-overlap cases with constant and heterogeneous treatment effects. In the
heterogeneous case, AIPW coverage was 94% with RMSE 0.112, compared with 75% and RMSE 0.464 for
IPW. Linear regression adjustment had 71% coverage and RMSE 0.126. The mean AIPW clipped share
was 0.127. This is one parametric simulation with correctly specified nuisance models, and its
Wilson intervals remain wide at 100 repetitions. It does not establish reliable inference when
positivity fails or performance on real data. The estimator uses iid-row inference by default.
For repeated observations within independent users, sites, or other groups, pass a `cluster`
column name. Cross-fitting then keeps each cluster in one held-out fold, and the confidence
interval uses a CR1 cluster-robust standard error with a t reference distribution. It requires at
least `folds` clusters in each treatment group. Do not include the cluster identifier as a model
covariate. Cluster-robust intervals can remain unreliable with few independent clusters.
The [cluster-count sensitivity study](docs/evaluations/cluster-count-sensitivity-20261228/cluster-count-sensitivity.md)
checks 20, 40, 80, and 200 clusters under one constant-effect randomized design. At 1,000
replicates per count, clustered interval coverage ranges from 93.9% to 96.1%. Each Wilson 95%
interval includes the nominal 95% rate. The iid intervals cover only 64.5% to 69.1% in this
design. These results show the effect of the shared cluster shock in this simulation. They do
not validate the method for other designs or establish a universal minimum cluster count.

Reproduce the checked-in report after installing the project dependencies:

```bash
python3 -m experiments.evaluate_cluster_count_sensitivity \
  --replicates 1000 --clusters 20 40 80 200 \
  --rows-per-cluster 4 --seed 20261228 \
  --json-out docs/evaluations/cluster-count-sensitivity-20261228/cluster-count-sensitivity.json \
  --markdown-out docs/evaluations/cluster-count-sensitivity-20261228/cluster-count-sensitivity.md
```

The [cluster-size imbalance study](docs/evaluations/cluster-size-imbalance-20261228/cluster-size-imbalance.md)
tests equal, moderate (2/6), and severe (1/7) cluster sizes at a fixed mean of four rows per
cluster. It keeps total sample size fixed within each cluster count and reports 95% Wilson
intervals for coverage. At 500 replicates, cluster-robust coverage ranged from 93.0% to 96.6%.
Eleven of the 12 pointwise Wilson intervals included 95%. The 80-cluster, 2/6 profile had 93.0%
coverage and an interval of 90.4% to 94.9%. The intervals are not adjusted for the 12 comparisons,
so this single result is a signal for further study, not a general conclusion. The effects are
constant, and the data are synthetic. This study does not establish behavior under confounding,
heterogeneous effects, arbitrary size distributions, or other small-sample corrections. Reproduce
its checked-in report with:

```bash
python3 -m experiments.evaluate_cluster_size_imbalance \
  --replicates 500 --clusters 20 40 80 200 \
  --size-profiles equal moderate severe --seed 20261229 \
  --json-out docs/evaluations/cluster-size-imbalance-20261228/cluster-size-imbalance.json \
  --markdown-out docs/evaluations/cluster-size-imbalance-20261228/cluster-size-imbalance.md
```

The [estimand study](docs/evaluations/cluster-estimand-heterogeneity-20261228/cluster-estimand-heterogeneity.md)
adds treatment-effect heterogeneity tied to cluster size. The effect is `2 + 0.5 × cluster size`.
This separates the row-weighted ATE from the cluster-weighted ATE: they are 5.125 and 4.0 in the
severe 1/7 profile. AIPW coverage is scored against the row-weighted target. In 500 replicates,
cluster-robust coverage ranged from 92.6% to 96.8%. One interval did not include 95%: 20 clusters
with the severe profile had 92.6% coverage and a pointwise Wilson interval of 90.0% to 94.6%.
The interval is not adjusted for the 12 scenarios. This is evidence for more study, not a general
validity claim. Reproduce the report with:

```bash
python3 -m experiments.evaluate_cluster_estimands \
  --replicates 500 --clusters 20 40 80 200 \
  --size-profiles equal moderate severe --seed 20261228 \
  --json-out docs/evaluations/cluster-estimand-heterogeneity-20261228/cluster-estimand-heterogeneity.json \
  --markdown-out docs/evaluations/cluster-estimand-heterogeneity-20261228/cluster-estimand-heterogeneity.md
```

```python
from dsal.causal.estimators import cross_fitted_aipw

estimate = cross_fitted_aipw(
    data,
    treatment="assigned_treatment",
    outcome="retained_revenue",
    covariates=["prior_spend", "account_age_days"],
    cluster="site_id",
)
```

The [clustered inference simulation](docs/evaluations/clustered-aipw-20261227/clustered-aipw.md)
compares the iid and cluster-robust intervals over 100 seeded repetitions. In this one synthetic
cluster-randomized design, the cluster interval covered the known effect in 94 of 100 runs
(Wilson 95% interval 0.875–0.972). The iid interval covered it in 63 of 100 runs (0.532–0.718).
Both methods had the same estimates. This result shows the cost of treating correlated rows as
independent in this design. It does not validate inference for every cluster structure. The
hard-tier `aipw` tool accepts the same optional `cluster` field. Standard-tier tool schemas remain
unchanged.

Reproduce the report with:

```bash
uv run python experiments/evaluate_clustered_aipw.py \
  --replicates 100 --clusters 200 --rows-per-cluster 4 --seed 20261227 \
  --json-out docs/evaluations/clustered-aipw-20261227/clustered-aipw.json \
  --markdown-out docs/evaluations/clustered-aipw-20261227/clustered-aipw.md
```

Clustered AIPW diagnostics now report how many clusters contain treated rows and how many contain
control rows. This helps expose sparse cluster-level assignment; it does not change the interval
calculation or certify that inference is reliable.

The [few-treated-cluster study](docs/evaluations/few-treated-clusters-20261228/few-treated-clusters.md)
holds the total at 20 clusters and changes the exact number assigned to treatment. It uses 1,000
replicates per allocation. With 2 treated clusters, the clustered interval covered the known effect
in 85.0% of runs (Wilson 95% interval 82.7%–87.1%). With 4 treated clusters, coverage was 92.7%
(90.9%–94.2%); the balanced 10/10 allocation reached 95.5% (94.0%–96.6%). These results show
undercoverage in this design when few clusters receive treatment. They do not set a universal
minimum. Report treated and control cluster counts with an estimate, and treat CR1 intervals with
few treated clusters as uncertain. Reproduce the report with:

```bash
uv run python experiments.evaluate_few_treated_clusters.py \
  --replicates 1000 --clusters 20 --treated-clusters 2 4 10 \
  --rows-per-cluster 4 --seed 20261228 \
  --json-out docs/evaluations/few-treated-clusters-20261228/few-treated-clusters.json \
  --markdown-out docs/evaluations/few-treated-clusters-20261228/few-treated-clusters.md
```

The same study runs an exact Fisher randomization test for a sharp, constant additive effect.
It enumerates all assignments with the observed treated-cluster count and tests the row-weighted
difference in means. Under this simulation, the non-rejection rate for the true effect was 95.0%,
95.5%, and 95.0% for 2, 4, and 10 treated clusters. With a true effect of 2, the test rejected a
zero-effect null in 13.9%, 17.9%, and 30.3% of runs. These results show nominal test size in this
randomized design and low power at the tested effect size, especially with few treated clusters.
They do not validate the test for other assignment mechanisms or heterogeneous effects.

`dsal.causal.randomization.did_randomization_test` applies exact randomization inference to a
balanced two-period panel. It uses each unit's post-minus-pre change and preserves the observed
treated-unit count, with an optional fixed count per block. Use it only when unit treatment was
assigned by the matching complete-randomization design. It tests a sharp, constant additive-effect
null. It does not apply to observational DiD, staggered treatment, unbalanced panels, or
heterogeneous-effect nulls. The method returns a p-value. It does not return a confidence interval.

```python
from dsal.causal.randomization import did_randomization_test

result = did_randomization_test(
    panel,
    unit="unit_id",
    time="period",
    treatment="treated_post",
    outcome="outcome",
    pre_period=2025,
    post_period=2026,
    null_effect=0.0,
)
```

The [DiD few-treated-cluster study](docs/evaluations/few-treated-cluster-did-20261229/few-treated-cluster-did.md)
compares the current CR1 normal interval, a `t(G − 1)` reference, and the exact design-based test.
With 2 treated units, the normal interval covered the true effect in 77.6% of runs for 20 units
and 72.0% for 40 units. The `t(G − 1)` interval covered 80.4% and 73.3%. Exact randomization
inference did not reject the true sharp effect in 95.5% and 95.0% of runs. This is one balanced,
randomized design. It does not justify a universal threshold or a general estimator change. See
MacKinnon and Webb's [randomization inference study for DiD with few treated clusters](https://doi.org/10.1016/j.jeconom.2020.04.024)
for broader method limits.

`dsal.causal.randomization.cluster_randomization_test` provides the exact test. Use it only when
clusters were assigned with equal probability among all allocations with the observed treated
count. For blocked assignment, pass the block column; the test preserves each block's treated
cluster count. A matched-pair design is supported when each pair is a block with one treated
cluster. Treatment and block membership must be constant within each cluster. The test supports
a sharp constant-additive-effect null; it does not test a weak average-effect null or correct
observational confounding. It returns a p-value, not a confidence interval. It uses a row-weighted
difference in means when cluster sizes differ. It does not support covariate-constrained
rerandomization. The function stops if exact enumeration needs more than 250,000 assignments.

The follow-up [delete-one-cluster comparison](docs/evaluations/few-treated-cluster-did-jackknife-20261230/few-treated-cluster-did-jackknife.md)
adds a jackknife standard error for this balanced two-group design. With two treated clusters,
coverage rose from 78.5% to 86.5% at 20 clusters and from 72.3% to 81.9% at 40 clusters. The
jackknife intervals were wider and still undercovered. This is evidence for this simulated design,
not a general small-sample fix or a production default. The 2026 [cluster-jackknife paper for
CSDID](https://arxiv.org/abs/2602.12043) studies a different estimator and does not validate this
TWFE comparison. Reproduce the follow-up with:

```bash
uv run python experiments/evaluate_did_few_cluster_coverage.py \
  --replicates 1000 --clusters 20 40 --seed 20261230 \
  --json-out docs/evaluations/few-treated-cluster-did-jackknife-20261230/few-treated-cluster-did-jackknife.json \
  --markdown-out docs/evaluations/few-treated-cluster-did-jackknife-20261230/few-treated-cluster-did-jackknife.md
```

The [exact randomization confidence-set follow-up](docs/evaluations/few-treated-cluster-did-randomization-ci-20261230/few-treated-cluster-did-randomization-ci.md)
inverts the same sharp-null test for every candidate constant effect. At two treated clusters, its
estimated coverage was 95.4% with 20 total clusters and 94.7% with 40; both Wilson intervals include
95%. The 40-cluster set had a mean hull width of 12.08, compared with 8.48 for the CR1 normal
interval. This gives near-nominal design-based coverage at a precision cost in this simulation.
The result applies only to the fixed-count randomized design and constant-effect sharp null. The
report gives the exact enumeration count and flags disconnected sets, whose convex hull is
conservative. Reproduce it with:

```bash
uv run python experiments/evaluate_did_few_cluster_coverage.py \
  --replicates 1000 --clusters 20 40 --seed 20261230 \
  --json-out docs/evaluations/few-treated-cluster-did-randomization-ci-20261230/few-treated-cluster-did-randomization-ci.json \
  --markdown-out docs/evaluations/few-treated-cluster-did-randomization-ci-20261230/few-treated-cluster-did-randomization-ci.md
```

### Stress-test intervals when cluster effects vary

The [heterogeneity study](docs/evaluations/few-treated-cluster-did-effect-heterogeneity-20261230/few-treated-cluster-did-effect-heterogeneity.md)
draws a fixed treatment effect for each cluster from `Normal(mean=2, SD=5)`, then randomizes
exactly 2, 4, or more clusters to treatment. It evaluates interval coverage against each replicate's
finite-population average cluster effect. With 2 treated clusters, the CR1 normal and t intervals
covered 72.9% and 74.8% of targets with 20 clusters, and 68.9% and 69.8% with 40 clusters. The
delete-one-cluster intervals covered 82.5% and 80.5%. The interval from sharp constant-effect
randomization-test inversion covered the average effect in 84.3% and 83.0% of these runs. These
rates are below 95%, but the last interval has no nominal coverage guarantee for an average effect
under heterogeneity. This is a stress test of the specified synthetic design, not a universal
coverage claim or a new inference method. It follows the distinction between sharp and average
effect targets in [clustered randomization-inference research](https://journals.sagepub.com/doi/10.1177/09622802251348999);
it does not reproduce that paper's proposed tests.

For a finite-sample interval that targets the finite-population average effect across clusters
and allows heterogeneous effects, use
[`bounded_cluster_ate_interval`](docs/bounded-cluster-ate-inference.md). It requires complete
fixed-count random assignment and defensible lower and upper bounds for every cluster's potential
outcome under both assignments. The bounds must include unobserved potential outcomes. The method
uses Hoeffding bounds for the treated and control means and a union bound. It can be very wide,
especially when the outcome range is wide or few clusters are assigned to either arm. It does not
apply to observational studies, blocked designs, or covariate-constrained assignment. It does not
make a sharp-null interval valid for a heterogeneous average effect; it gives a separate, explicit
finite-sample bound.

Reproduce the 1000-replicate study with:

```bash
uv run python -m experiments.evaluate_did_effect_heterogeneity \
  --replicates 1000 --clusters 20 40 --mean-effect 2 \
  --effect-heterogeneity-sd 5 --cluster-trend-sd 2 \
  --individual-noise-sd 1 --seed 20261231 \
  --json-out docs/evaluations/few-treated-cluster-did-effect-heterogeneity-20261230/few-treated-cluster-did-effect-heterogeneity.json \
  --markdown-out docs/evaluations/few-treated-cluster-did-effect-heterogeneity-20261230/few-treated-cluster-did-effect-heterogeneity.md
```

```python
from dsal.causal.randomization import cluster_randomization_test

test = cluster_randomization_test(
    data,
    treatment="assigned_treatment",
    outcome="retained_revenue",
    cluster="site_id",
    null_effect=0.0,
)

# For randomized assignment within blocks, such as matched pairs:
blocked_test = cluster_randomization_test(
    data,
    treatment="assigned_treatment",
    outcome="retained_revenue",
    cluster="site_id",
    null_effect=0.0,
    block="pair_id",
)
print(test.to_dict())
print(blocked_test.to_dict())
```

### Separate confounding adjustment from clustered standard errors

The [clustered confounding study](docs/evaluations/cluster-confounding-aipw-20261228/cluster-confounding-aipw.md)
uses cluster-level observational treatment. A measured pre-treatment variable predicts both
treatment and outcome. It compares AIPW with and without that variable across four designs: both
nuisance models correct, only the propensity model correct, only the outcome model correct, and
neither correct. This separates the effect of adjustment from the effect of clustered standard
errors. The study uses synthetic data and a linear nuisance model with one optional quadratic term.
Its results do not establish performance with real data or flexible machine-learning models.

```bash
uv run python experiments/evaluate_cluster_confounding.py \
  --replicates 500 --clusters 60 --rows-per-cluster 4 --seed 20261229 \
  --json-out docs/evaluations/cluster-confounding-aipw-20261228/cluster-confounding-aipw.json \
  --markdown-out docs/evaluations/cluster-confounding-aipw-20261228/cluster-confounding-aipw.md
```

### Evaluate a fixed treatment policy

`cross_fitted_policy_value` estimates the mean outcome under a precomputed binary treatment rule.
It uses cross-fitted propensity and treatment-specific outcome models, then reports doubly robust
value estimates for the rule, treat-all, and treat-none. Policy improvements use paired score
differences. The policy must use pre-treatment features and must be frozen or trained on separate
data. Evaluating a rule learned from these same outcomes can give optimistic results. The outcome
is interpreted so that higher values are better. The default inference assumes iid rows. For
repeated observations within independent users, sites, or other groups, pass the cluster column
name. The estimator then keeps each cluster in one cross-fitting fold and uses cluster-robust
standard errors with a t reference distribution. A small number of clusters can still give poor
inference. The estimator does not handle stochastic rules, unmeasured confounding, or positivity
failure.

```python
from dsal.causal.estimators import cross_fitted_policy_value

# `treat_if_positive` is a frozen rule built from pre-treatment features.
evaluation = cross_fitted_policy_value(
    data,
    treatment="assigned_treatment",
    outcome="retained_revenue",
    covariates=["prior_spend", "account_age_days"],
    policy="treat_if_positive",
    folds=5,
    seed=20261221,
)
print(evaluation.to_dict()["improvement_vs_treat_all"])
```

For grouped data, add `cluster="site_id"`. Do not also include the cluster identifier as a
covariate. Clustered inference requires at least two clusters and can remain unreliable when the
number of independent clusters is small.

To check the same frozen rule within each observed segment, use
`cross_fitted_policy_value_by_group`. It reports the overall estimate and separate estimates
with nuisance models fit within each group. All observed groups must support the requested folds.
The default group intervals are pointwise 95% intervals. An optional Bonferroni adjustment can
cover all five reported estimates across all groups as one family. These intervals describe policy
value within each group. They do not establish fairness or prove treatment-effect heterogeneity.
See the [grouped policy evaluation guide](docs/grouped-policy-value.md).

Run the deterministic synthetic example with `python examples/grouped_policy_value_demo.py`. It
prints JSON with two regions that have different known treatment effects.

~~~python
from dsal.causal.estimators import cross_fitted_policy_value_by_group

evaluation = cross_fitted_policy_value_by_group(
    data,
    treatment="assigned_treatment",
    outcome="retained_revenue",
    covariates=["prior_spend", "account_age_days"],
    policy="treat_if_positive",
    group_column="region",
    folds=5,
    seed=20261221,
    cluster="site_id",
    familywise_alpha=0.05,
)
print(evaluation.to_dict()["groups"])
~~~

### Plan a budget-constrained treatment allocation

`allocate_treatment` uses a mixed-integer optimizer to choose a treatment subset from estimated
incremental benefits and unit costs. It maximizes total estimated net benefit under a budget and
optional treatment-count limit. An optional per-group treatment cap can represent operational
capacity limits. It does not estimate causal effects or establish fairness. Estimate benefits on
separate training data, freeze the allocation before outcomes, then evaluate the policy on an
independent cohort with `cross_fitted_policy_value`. `allocate_treatment_risk_adjusted` accepts
joint bootstrap or posterior benefit draws and optimizes a weighted blend of average value and
lower-tail CVaR under the same constraints. Preserve the dependence between candidates in each
draw. See the [workflow, risk-aware method, and limits](docs/causal-budgeted-allocation.md).

The reported lift is an estimate of outcome change against the stated baseline. It is not a
recommendation to treat any person or account. Review overlap and policy-weight diagnostics before
you use the estimate.

The causal `pretrend_test` tool also returns an `honest_did_inputs` object when period labels are
numeric and equally spaced. It contains the ordered event-study coefficients and their full
unit-clustered covariance matrix, with the omitted reference period excluded. You can pass it to
the established [HonestDiD R package](https://github.com/asheshrambachan/HonestDiD) to test how
your conclusion changes when parallel trends may be violated. DS Decision Agents does not claim that the
ordinary pre-trend test proves parallel trends. The export is unavailable for nonnumeric or
unequally spaced periods because the HonestDiD input would need a valid period scale.

```r
library(HonestDiD)
library(jsonlite)

# Save the JSON returned by the causal pretrend_test tool as pretrend.json.
x <- fromJSON("pretrend.json")$honest_did_inputs
robust <- createSensitivityResults_relativeMagnitudes(
  betahat = unlist(x$betahat),
  sigma = as.matrix(x$sigma),
  numPrePeriods = x$num_pre_periods,
  numPostPeriods = x$num_post_periods,
  Mbarvec = seq(0, 2, by = 0.5)
)
print(robust)
```

Reproduce the simulation after setup:

```bash
uv run python experiments/evaluate_aipw_doubly_robust.py \
  --replicates 100 --n 2000 --seed 20261217 \
  --out docs/evaluations/aipw-crossfit-20261217
```
```

## Related portfolio repos

See [docs/PORTFOLIO_EVALS.md](docs/PORTFOLIO_EVALS.md) for how this simulator lines up with [TraceBench](https://github.com/Rajkumar-Ravichandran/TraceBench) trace regression and [knowledge-graph-data-agent](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent) warehouse evals.

## Layout

```
src/dsal/
  abtest/       simulator, stats tools, analysis layer, gated agent, evaluation
  rca/          scenario generator, decomposition tools, agent with critic, evaluation
  causal/       SCM simulator, estimators and diagnostics, agent, grounded scoring
  decide_cli.py the `decide` command
experiments/    run descriptions and the run queue
```
