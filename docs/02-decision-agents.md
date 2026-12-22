# Day 2: Agents where statistical judgment is the hard part

**Headline.** With every number computed by tested code and every claim required to cite a tool
output, a local 9B model made zero false ship decisions across 45 A/B tests and matched or beat
hand-written rules on causal identification. On metric investigation, the LLM and a deterministic
baseline fail on opposite cases, which argues for a hybrid rather than either alone.

All runs: Qwen3.5 9B via Ollama on an Apple M4 Max, temperature 0, one seed. Intervals bootstrap
over scenarios. Reproduce with `experiments/run_day2.sh`; baselines with the `rules` / `--baseline`
/ `baseline:*` options of the `decide` command.

## Experimentation agent: 82.2% correct, 0 false ships

45 simulated experiments, 5 per trap family. The agent froze its analysis plan before reading
outcomes in 45 of 45 runs.

| Trap family | Agent accuracy |
|---|---|
| clean win, clean null, clean loss | 5/5 each |
| guardrail regression, novelty effect, peeking | 5/5 each |
| Simpson's paradox | 4/5 |
| underpowered | 2/5 |
| sample ratio mismatch | 1/5 |
| **overall** | **82.2% (95% CI 71.1-93.3)**; false-ship rate **0%** |

- **Every error was on the safe side.** The 8 misses were "hold" or "stop" where the truth was
  "invalid experiment" (sample ratio mismatch) or "insufficient evidence" (underpowered). The agent
  never shipped a change that should not ship.
- **What it gets wrong is a vocabulary distinction, not a statistics one.** It sees the failed
  SRM test or the low power and declines to ship, but picks the wrong label for why. That is cheap to
  fix with a decision-label definition in the prompt, and a natural target for training (Day 3).
- **The rules baseline scores 45/45,** but that is an upper bound: the scenarios were designed around
  the same decision tree. The LLM's value would be on cases the tree does not cover.

## Causal agent: 40/40, which says more about the benchmark than the agent

| Policy | Accuracy (95% CI) |
|---|---|
| Regress on every pre-treatment covariate | 37.5% (22.5-52.5) |
| Hand-written design rules | 87.5% (77.5-97.5) |
| **Qwen3.5 9B agent** | **100% (40/40)** |

- The agent chose a valid strategy in every case, abstained in all 15 cases where abstaining was
  correct and in none where it wasn't, and every interval covered the true effect. Every estimate was
  copied from the cited estimator call.
- It beat the design rules exactly where expected: **unobserved confounding**, where the warning sign
  is in the written description of how treatment was assigned, not in the data.
- **The honest reading: these 40 scenarios are too easy for a 9B model with good tools.** A score of
  100% has no headroom and cannot separate models. StatArena (Day 3) needs harder causal tasks:
  ambiguous narratives, several plausible instruments, partial pre-trend violations, and staggered
  adoption.

## Metric investigation: LLM and baseline fail on opposite cases

| Family | Baseline exact match | Agent exact match |
|---|---|---|
| data quality (missing load) | 0/5 | **5/5** |
| expected seasonality | 0/6 | **6/6** |
| single-slice drop | **6/6** | 4/6 |
| rate change | **6/6** | 3/6 |
| mix shift | **6/6** | 0/6 |
| noise only | **5/5** | 1/5 |
| two causes | 0/6 | 1/6 |
| **overall** | **57.5% (42.5-72.5)** | 50.0% (35.0-65.0) |

- **The agent wins on judgment:** it never called an expected seasonal change or noise an incident
  (false-incident rate 0% vs. 55% for the baseline) and caught every data issue (vs. none).
- **The baseline wins on arithmetic-shaped tasks:** mix shifts, clean single causes, and confirming
  that noise is noise.
- **So the right design is a hybrid:** run the deterministic significance test and decomposition
  first, then let the LLM decide the judgment calls (is this expected, is this a data problem, is
  the decomposition telling a mix story). That is a concrete, testable next step.
- **Two causes defeat both.** Each finds one cause and stops.

### Follow-up: the hybrid, scored on the same 40 scenarios

`src/dsal/rca/hybrid.py` merges the two per scenario: a data issue reported by the agent wins;
otherwise a change the deterministic test calls insignificant is noise; otherwise the agent decides
whether a real change was expected, and the rules supply the root causes.

| | Rules | LLM | Hybrid |
|---|---|---|---|
| Exact match | 57.5% | 50.0% | **85.0%** |
| Root-cause precision / recall | 0.83 / 0.83 | 0.67 / 0.57 | **1.00 / 0.83** |

The hybrid is perfect on six of seven families and still 0/6 on two causes. **Caveat:** the merge
rule was designed after looking at these results, so 85% is in-sample.

### Follow-up: a deterministic fix for two causes

The single top-contributor rule can only ever name one cause. `src/dsal/rca/baselines.py` instead
flags slices that **stand out within their own dimension**: a slice that caused the change moved
far more than its siblings, while spillover from a cause in another dimension moves all values of a
dimension about equally. A candidate must exceed its siblings' median change by at least 10 points
and by at least half as much as the strongest candidate. Before the rules name a slice, its
slice-level significance result must also pass Holm family-wise correction across every value in
every scanned dimension. This limits false slice claims from repeated testing. Rate metrics keep the
old rule.

Thresholds were chosen after inspecting scenario sets 0 and 1; scenario sets 5-9 (200 scenarios)
were never looked at before this check:

| Family (scenario sets 5-9) | Top contributor | Multi-cause |
|---|---|---|
| two causes | 0/30 | **30/30** |
| single-slice drop, rate change, mix shift, noise | 115/115 | 115/115 |
| data quality, expected seasonality | 0/55 | 0/55 |
| **overall** | 57.5% | **72.5%** |

The remaining misses are exactly the judgment families, where the LLM was perfect. Using the
multi-cause rules inside the hybrid gives **40/40 on the original scenarios, with root-cause
precision and recall of 1.0**, but the LLM half of that number is in-sample. The deciding check is
`experiments/run_hybrid_validation.sh`, on scenario set 10, which no tuning has touched; it needs the
local model and runs on the next machine.

What this says about the benchmark: rca's arithmetic families are solvable by careful deterministic
analysis, so the signal that separates agents is the judgment families (expected changes, data
issues). StatArena's rca reward should weight those families more, or add harder judgment cases.
- **The critic barely fired:** it dropped 1 of 31 claims. The agent rarely asserts something no tool
  output supports; it more often stops investigating too early.

### Reliability: 6 of 40 episodes crashed

Crashes concentrated in mix-shift scenarios. Prompts were only ~7,000 tokens, so this was not a
context overflow: single model calls ran 400-640 seconds, the signature of the model's hidden
reasoning running away until the 300-second timeout. `ds-agent-core` now caps output tokens per call
(default 4,096) so a runaway turns into a short, recoverable reply. Scores above count crashes as
failures, which understates the agent on mix shift.

## What carries into StatArena

- Experimentation: keep all nine trap families; add definitions so label errors and judgment errors
  are distinguishable; reward safe-but-wrong decisions partially (0.3), shipping wrongly with 0.
- Investigation: reward both the flags and root-cause F1, so the hybrid design shows up in the score.
- Causal: raise difficulty before using it to compare or train models; at 100%, it has no signal.
  Done as a separate hard tier (`--tier hard`, 8 families x 5); the standard 40 are unchanged.

## Causal hard tier

| Family | Trap | Graded answer |
|---|---|---|
| ambiguous_narrative | Story names a health score as a driver of opt-in; only the dictionary says whether the stored value is from before or after launch | Adjust for it when it was recorded before launch, never when after |
| competing_instruments | Two strong instruments; the stronger one was targeted and came with local ads | 2SLS with the random one (`invalid_instrument` otherwise) |
| conditional_instrument | Invitation randomized 80/20 within spend tier | 2SLS conditioning on the tier (`missing_confounder` otherwise) |
| pretrend_last_period | Treated units depart from the comparison group only in the last pre-period | Drop that period if the story explains it (a partial shutdown), otherwise abstain |
| pretrend_subgroup | One market type has its own trend | DiD on the market type with parallel pre-trends, `estimand=ATT_subgroup` |
| staggered_adoption | Three waves, effects that build over time; two-way fixed effects is biased low | `staggered_did` (group-time DiD with never-treated or not-yet-treated controls) |
| overlap_failure | Almost every enterprise account is treated | Restrict to non-enterprise (`ATE_subgroup`) when the decision is about them; abstain when the question needs everyone |
| mediator_trap | Team asks to control for post-launch usage; question is the total effect | Do not adjust for usage |

Each label is backed by the data. Every scenario is redrawn until the naive interval misses the truth, the
diagnostics agree with the label, and the intended interval covers the truth. Without that
conditioning the intended estimators cover 90-100% of the time.

Baselines: `adjust_all` 5.0% (2/40), `design_rules` 10.0% (4/40). Running the intended approach
through the agent's tools scores 40/40.

The hard tier now includes a cross-fitted AIPW tool for cross-sectional ATEs. Its logistic
propensity model and arm-specific linear outcome models use five stratified folds. A separate
100-replicate simulation tests coverage when either nuisance model is misspecified. It reports
nominal-range coverage in both tested cases, while also showing higher AIPW RMSE than IPW when the
propensity model is correct and the outcome model is misspecified. This is synthetic estimator
evidence. It does not measure LLM tool selection or performance on real data. See the
[protocol and results](evaluations/aipw-crossfit-20261217/aipw-simulation.md).
