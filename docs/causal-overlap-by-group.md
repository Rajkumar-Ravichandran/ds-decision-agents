# Causal overlap diagnostics by group

`overlap_by_group` checks treatment support within each value of a segment column. It fits one
logistic propensity model on the full input, then reports diagnostics inside each observed group.
The fitted model is not refit within groups.

~~~python
from dsal.causal.estimators import overlap_by_group

diagnostics = overlap_by_group(
    data,
    treatment="assigned_treatment",
    covariates=["prior_spend", "account_age_days", "region"],
    by="region",
    clip=0.01,
)
~~~

Each group includes its row and treatment counts, treated share, raw propensity range, share of
raw propensities outside `[0.05, 0.95]`, clip value, share changed by clipping, treated and
control effective sample sizes, maximum observed inverse-probability weight, and weight
coefficient of variation. The effective sample size is calculated within the observed treatment
arm as `(sum(weights) ** 2) / sum(weights ** 2)`. It is `null` when that arm has no rows.

The effective sample sizes use inverse-probability weights from the fitted propensity, clipped
to `[clip, 1 - clip]`. The raw propensity range remains unclipped so the output does not hide
extreme predictions. Compare results across reasonable clip values as a sensitivity check. A
clipped estimate can be biased when clipping changes true propensities. A finite effective sample
size does not prove positivity, remove unmeasured confounding, or establish that a subgroup effect
is identified. If a segment has no treated or no control rows, the observed data do not support
the corresponding causal comparison in that segment.
