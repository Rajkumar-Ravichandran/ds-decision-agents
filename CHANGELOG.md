# Changelog

This file records user-visible project changes by date.

## 2027-01-02

- Reject sequential binary sample sizes and look counts outside the supported 64-bit range before calling SciPy. Apply the same bound when loading saved schedules.
- Validate probability and outcome inputs consistently in binary calibration metrics and memory/causal evaluation. Convert oversized numeric inputs to clear validation errors instead of leaking `OverflowError`.
- Add paired workflow comparisons for complete, design-matched agent runs. Bootstrap task clusters after averaging model seeds within each task. Report workflow completion, decision grade, end-to-end success, and stage-level differences with explicit simulator limits. Add an offline synthetic example.

- Add a local end-to-end workflow scorecard for saved A/B, RCA, and causal runs. Report workflow-stage completion separately from the existing simulator decision grade, and retain a result-only score when older runs have no workflow trace.

- Improve the DS Decision Analyst skill's Socratic practice protocol. It now waits for learner answers, adapts the next question, gives a small hint when needed, and delays the case conclusion until the learner attempts an answer. Add a regression test for these teaching rules.

- Add a portable DS Decision Analyst skill. It routes agent practice and benchmark requests to deterministic project commands and states the simulation, data, and model boundaries. Test its metadata and command links.

## 2027-01-01

- Write memory calibration JSON reports atomically so an interrupted or failed report write does not replace a prior complete report with partial data. Add CLI coverage for write failure.

- Extend grouped overlap diagnostics with clipped inverse-probability weight variation and
  treated/control effective sample sizes. Keep raw propensity ranges visible and report
  missing-arm effective sample sizes as unavailable.
- Add optional Bonferroni-adjusted family-wise intervals across all reported group policy estimates. Keep pointwise intervals as the default and report the correction scope.

- Add paired scenario-bootstrap intervals for prompt-ablation safety and efficiency outcomes. Average repeated model seeds within each scenario before resampling, and document latency limits.
- Add local seal and verify commands for completed evaluation runs. The manifest records hashes
  and byte sizes for standard artifacts without copying their contents.
- Include the control and treatment rate intervals in the sequential binary A/B report, and verify that the reported treatment-effect interval follows from their endpoints.
- Add optional preregistered binary A/B look schedules. The CLI checks arm sample sizes against the selected look and reports a schedule hash for later audit.
- Add a binary A/B monitoring command with exact, Bonferroni-adjusted confidence intervals across a preregistered finite number of looks. Document its design conditions and limits; add input, CLI, and repeated-peek null simulation checks.
- Marked zero-variation delete-one-cluster jackknife inference as unavailable, including variation at floating-point noise scale. The estimator retains its point estimate and returns null uncertainty fields instead of a zero-width interval and `p = 0`; the stress evaluator keeps these point estimates for bias and RMSE, excludes their intervals from coverage, and counts inference failures separately.
- Added explicit coverage for missing cluster IDs.

## 2026-12-31

- Corrected the reproduced 200-scenario multi-cause RCA baseline to 72.0% exact match (95% CI 65.5-78.0) and 29/29 two-cause cases; the prior README values did not match the current deterministic run.
- Require paired A/B prompt runs to carry the same valid source fingerprint, so comparisons cannot mix code revisions; document the rerun rule and add mismatch and malformed-provenance coverage.
- Sync each evaluation result row, recover from a torn final JSONL row, and atomically replace config and summary files across A/B, RCA, and causal runners.
- Count leave-one-cluster-out estimates of exactly zero as loss of effect direction when the full-sample estimate is nonzero; add positive, negative, and zero-effect regression cases.
- Report cluster-size imbalance and leave-one-cluster-out effect sensitivity from the cluster standardization jackknife fits, following recent CARE diagnostic guidance.
- Added explicit fixed cluster-population weights for individual-average cluster-trial estimates. Results report the weight source, and the docs state when observed row counts can define the target.
- Reject empty, negative, non-integer, or duplicate model seeds in all evaluation runners. This prevents duplicate scenario/seed rows from inflating evaluation sample sizes.
- Centered two-sided exact Bernoulli cluster randomization statistics on the candidate effect.
  This fixes p-values for nonzero sharp-null effects under unequal assignment probabilities.
- Added model-robust standardization for cluster-average and individual-average effects in cluster-randomized trials, with delete-one-cluster jackknife inference.
- Added input validation, worked documentation, and seeded simulations that compare adjusted and unadjusted estimates under size-related effect heterogeneity and baseline-linked assignment probabilities.
- Added exact probability-weighted randomization inference for independent cluster Bernoulli assignment with known, unequal probabilities.

## 2026-12-30

- Added a finite-sample bounded-outcome interval for the cluster-average effect under complete randomization.
- Added a reproducible stress study for few-cluster DiD intervals under heterogeneous effects.
- Added exact randomization-based difference-in-differences confidence sets and stabilized interval inversion.
- Added a delete-one-cluster jackknife evaluation for clustered difference-in-differences.
- Added a simulation report for heterogeneous augmented inverse-probability weighting (AIPW) results.

## 2026-12-29

- Added grouped policy-value evaluation and a runnable example for policy evaluation by group.
- Added risk-adjusted causal treatment allocation.
- Reported usable coverage and failures in clustered AIPW output.
