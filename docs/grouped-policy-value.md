# Evaluate a fixed policy by group

`cross_fitted_policy_value_by_group` reports the value of one frozen binary treatment rule for
the full evaluation sample and for each observed group. It uses the same doubly robust value
estimand and baselines as `cross_fitted_policy_value`.

## Why use this

An overall policy value can hide groups where the rule performs poorly. A group breakdown can
show where the estimated value differs and where the evaluation has weak support. Use it after
you create and freeze a policy. Do not use the evaluation outcomes to train or tune that policy.

## Example

Run `python examples/grouped_policy_value_demo.py` to see a complete synthetic example and its
JSON output. The script uses no private data or external service.

~~~python
from dsal.causal.estimators import cross_fitted_policy_value_by_group

result = cross_fitted_policy_value_by_group(
    evaluation_data,
    treatment="assigned_treatment",
    outcome="retained_revenue",
    covariates=["prior_spend", "account_age_days"],
    policy="frozen_treatment_rule",
    group_column="region",
    folds=5,
    seed=20261221,
    cluster="site_id",
    familywise_alpha=0.05,
)

for group in result.groups:
    estimate = group.result.improvement_vs_treat_none
    print(group.group_value, group.n, estimate.estimate, estimate.ci_low, estimate.ci_high)
~~~

The result includes the overall policy value, treat-all and treat-none baselines, and paired
improvements from both baselines. Each group result uses nuisance models fitted within that group.
This avoids using a pooled model that can hide differences in the group-specific outcome or
propensity relations.

## Reading the result

- Compare each group’s policy value and paired lift with the same group’s baselines.
- Review group size, overlap, clipped propensity share, and policy-weight effective sample size.
- When rows are clustered, pass the cluster column. Each group must contain enough independent
  clusters and both treatment arms for the requested folds.
- The function fails when an observed group cannot support cross-fitting. It does not drop that
  group silently.
- The overall estimate is fitted on all rows. It is not a weighted average of group estimates when
  subgroup models differ.
- By default, the five intervals in each group are pointwise 95% intervals. Set
  `familywise_alpha=0.05` to apply a Bonferroni adjustment across all five reported estimates in
  every group. The result reports the correction and family size. Overall intervals remain
  pointwise. The adjustment targets the family-wide error rate for those listed group intervals
  under the estimator's interval approximations. It does not establish fairness or causal
  identification.

## Limits

This function estimates policy value within observed groups. It does not estimate treatment-effect
heterogeneity, test fairness, or recommend a treatment. By default, its pointwise 95% intervals
are not adjusted for multiple comparisons. Small groups and few clusters can produce unreliable estimates.
The usual causal identification assumptions still apply. The policy must be fixed before outcomes
are observed, and the nuisance models must be adequate within each group.
