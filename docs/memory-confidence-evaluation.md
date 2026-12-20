# Agent memory confidence evaluation

Agent memory systems can return confidence with a belief and change that confidence when new evidence arrives. [Hindsight](https://github.com/hindsightai/hindsight) is one current example. Its [paper](https://arxiv.org/abs/2512.12818) describes evolving opinions with confidence and lists the lack of formal user validation as a limit. This evaluator measures a narrower, testable question: **do supplied confidence values track labelled truth, and do they move in the expected direction when evidence arrives?**

The evaluator runs locally. It needs no model, API key, database, or hosted service.

## Run the example

```bash
uv run decide memory-calibration \
  --input examples/memory-confidence-eval.jsonl \
  --bootstrap-replicates 1000 \
  --seed 20261220 \
  --out output/memory-confidence.json
```

The example has 24 synthetic cases and two synthetic confidence policies. It is a CLI smoke example. It is not a result about Hindsight, another memory product, or real users.

## Input format

Each JSONL row is one belief update by one system for one case. Use a stable `case_id` for all related beliefs that share one scenario. The evaluator resamples case IDs as clusters, so related beliefs from one scenario do not act like independent cases.

```json
{"system":"memory-v1","case_id":"case-17","belief_id":"preference-3","network_type":"opinion","outcome":1,"confidence_before":0.45,"confidence_after":0.82,"evidence_effect":"support"}
```

Required fields:

| Field | Meaning |
|---|---|
| `system` | Memory policy or system label. Use one stable value per evaluated system. |
| `case_id` | Independent scenario or user case. |
| `belief_id` | Stable identity for the time-scoped claim. |
| `network_type` | System-defined class, such as `world`, `experience`, `observation`, `opinion`, `mental_model`, or `page`. |
| `outcome` | Gold truth for the claim at the evaluation time: integer `0` or `1`. |
| `confidence_before` | Probability, from 0 to 1, before the new evidence. |
| `confidence_after` | Probability, from 0 to 1, after the new evidence. |
| `evidence_effect` | Gold expected direction: `support`, `contradict`, or `neutral`. The evaluator does not infer evidence quality. |

The `(system, case_id, belief_id)` combination must be unique. Define each claim and evaluation time so that `outcome` has one clear meaning. If the underlying world changes, use separate time-scoped claims or cases.

## Report measures

- **Brier score:** mean squared probability error. Lower is better.
- **Log loss:** penalizes confident errors. Lower is better. Exact 0 and 1 probabilities are clipped at `1e-15` for finite output.
- **Expected calibration error (ECE):** weighted confidence-to-accuracy gap across fixed-width bins. This depends on the chosen bin count and can be unstable with small samples.
- **Brier improvement:** before-update Brier score minus after-update Brier score. Positive values mean the updates improved probability accuracy.
- **Directional update rate:** share of support cases where confidence increased and contradiction cases where confidence decreased. This measures direction only; it does not measure whether the size of the change was correct.
- **Neutral change rate:** share of neutral-evidence cases where confidence changed by more than `1e-12`. A high value can show updates without new evidence.
- **Case-cluster bootstrap intervals:** 95% percentile intervals for Brier improvement and directional update rate. The evaluator returns no interval when a system has fewer than two independent cases.
- **Paired system comparisons:** for matching `(case_id, belief_id)` rows with the same gold labels, report after-update Brier and log-loss differences, Brier-improvement differences, directional-rate differences, and case-cluster bootstrap intervals. Differences are `system_a - system_b`; a negative after-update Brier or log-loss difference favors system A. Unmatched rows are excluded and counts are reported.
- **Network breakdown:** the same scores for each supplied `network_type`.
- **Input fingerprint:** file-based runs record the exact input size, row count, and SHA-256 digest so another run can use the same labelled data.

## Limits and study design

Confidence must mean a probability that the labelled claim is true. Do not use an uncalibrated rank, confidence badge, or verbal label without an explicit adapter. The evaluator does not decide whether a source supports a claim. The dataset author supplies `evidence_effect` and ground truth.

Use a held-out case set. Do not tune confidence mappings, bins, or update rules on the cases used for the final report. Include independent cases for confirming evidence, contradictory evidence, duplicates, dependent sources, stale facts, delayed corrections, and no-new-evidence controls. Keep repeated beliefs from one case under the same `case_id`.

The current schema scores paired confidence before and after a labelled update. It does not calculate citation precision, correction delay, or source-dependence handling. TraceBench can check trace structure and citation lineage; this evaluator focuses on statistical calibration against known outcomes.
