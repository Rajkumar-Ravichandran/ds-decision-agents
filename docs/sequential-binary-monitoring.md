# Binary A/B monitoring at planned interim looks

The ordinary two-proportion test assumes one fixed-horizon analysis. Repeatedly checking its
p-value and stopping when it is small can raise the false-positive rate. This command supports
one binary outcome at one look in a finite schedule that was fixed before the experiment.

```bash
decide abtest-sequential-binary \
  --control-successes 200 --control-n 1000 \
  --treatment-successes 400 --treatment-n 1000 \
  --look-number 3 --planned-looks 5 --alpha 0.05
```

To check arm sample sizes against a saved schedule, use `--schedule` instead of setting the
look count and alpha on the command line:

```bash
decide abtest-sequential-binary \
  --control-successes 20 --control-n 80 \
  --treatment-successes 28 --treatment-n 80 \
  --look-number 2 --schedule examples/binary-look-schedule.json
```

The schedule uses `schema_version`, `alpha`, and an ordered `looks` list. Each look defines
`control_n` and `treatment_n`. The command checks that the selected look and both sample sizes
match the file; sample sizes must stay the same or increase across looks. It then reports its
SHA-256 hash. Save the schedule before data review and retain
the hash with the experiment record. The hash does not prove when the schedule was created or
prevent a user from replacing the file.

The result gives each arm's success-rate interval and the estimated treatment-minus-control
difference interval. The difference bounds are the treatment lower bound minus the control upper
bound, and the treatment upper bound minus the control lower bound. This makes the reported
subtraction auditable. It does not return a conventional p-value or a ship decision. Zero outside
the difference interval means the specified difference is separated from zero at this look under
the stated coverage scope.
For the example above, the estimate is `0.20`, and the interval is about `[0.091, 0.305]`.

## Coverage method

For each arm at each planned look, the code computes a two-sided Clopper-Pearson interval. It
allocates `alpha / (2 * planned_looks)` to each arm interval. Clopper-Pearson coverage is at least
its nominal level. A union bound across both arms and all planned looks gives at least
`1 - alpha` simultaneous coverage for both rates. Subtracting the control interval from the
treatment interval gives a risk-difference interval with the same family-wise coverage guarantee.

This is a finite-look method. It is deliberately simpler and more conservative than an anytime
confidence sequence. Research and production systems also use anytime-valid confidence sequences
for unrestricted continuous monitoring; the Adobe platform paper describes one such deployment.
This command must not be described as anytime-valid. See [Maharaj et al. (2023)](https://arxiv.org/abs/2302.10108)
and [Turner and Grünwald (2022)](https://ir.cwi.nl/pub/31674).

## Required design conditions

- The outcome is Bernoulli: each observation is zero or one.
- The metric is one preselected primary outcome. The interval does not adjust for multiple metrics,
  segments, or alternative outcomes.
- The number of looks and the sample size in each arm at every look are fixed before outcomes are
  inspected. Stop only at one of these looks. Do not add a look or change its sample size after
  seeing results.
- The two arm samples represent independent Bernoulli observations. The method does not handle
  clusters, repeated observations per person, adaptive assignment, or continuous outcomes.
- Randomization quality, data integrity, novelty, guardrails, and practical effect size need
  separate checks. This interval does not authorize a product launch.

The CLI accepts aggregate counts. It does not read or save individual-level data. The planned
sample-size schedule is a user preregistration duty; the command checks the look number and budget,
but it cannot verify how the schedule was selected.

## Verification

`tests/test_abtest_sequential_binary.py` checks input boundaries, endpoint cases, CLI output, and a
seeded null simulation across three scheduled looks. The simulation is a regression check. The
coverage guarantee comes from the exact per-arm intervals and Bonferroni allocation above, not from
the simulation result.
