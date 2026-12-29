# Budget-constrained treatment allocation

`allocate_treatment` turns row-level benefit and cost estimates into a binary treatment plan.
It uses a mixed-integer linear program to maximize total estimated net benefit under a total
budget and an optional treatment-count limit. The solver can select different combinations when
unit costs differ. It does not choose a simple score cutoff.

Use `group_column` and `max_treated_per_group` together to limit selections within each group.
The group column must exist once and contain no missing values. The cap must be a non-negative
integer. Group caps apply in addition to `budget` and `max_treated`. They are operational
constraints, not fairness guarantees.

## Example

```python
import pandas as pd

from dsal.causal.allocation import allocate_treatment

candidates = pd.DataFrame(
    {
        "estimated_incremental_value": [34.0, 20.0, 18.0, 12.0],
        "intervention_cost": [20.0, 8.0, 7.0, 4.0],
        "region": ["west", "west", "east", "east"],
    },
    index=["account-a", "account-b", "account-c", "account-d"],
)

plan = allocate_treatment(
    candidates,
    expected_benefit="estimated_incremental_value",
    treatment_cost="intervention_cost",
    budget=15.0,
    max_treated=3,
    group_column="region",
    max_treated_per_group=1,
)

print(plan.decisions)
print(plan.to_dict())
```

The benefit and cost columns must use the same units. The benefit must represent the estimated
incremental value caused by treatment, such as incremental contribution margin. The optimizer
subtracts cost from benefit and selects only candidates with positive estimated net benefit.
It preserves the input row order and index in `plan.decisions`.

## Valid evaluation workflow

1. Estimate each candidate's treatment benefit from pre-treatment features. Use a defensible
   causal design and fit the benefit model without the outcomes used for final evaluation.
2. Use the optimizer to make a frozen allocation for a separate evaluation cohort.
3. Record the decisions before treatment starts. Do not change them after observing outcomes.
4. Evaluate the frozen policy with `cross_fitted_policy_value` on the independent cohort when its
   identification assumptions are credible.
5. Report the realized rollout separately. The value estimate does not establish that the model
   will remain valid after deployment.

```python
from dsal.causal.estimators import cross_fitted_policy_value

# evaluation_data must contain decisions recorded before outcomes were observed. The benefit
# model used to create those decisions must not use these evaluation outcomes.
evaluation = cross_fitted_policy_value(
    evaluation_data,
    treatment="assigned_treatment",
    outcome="incremental_value",
    covariates=["prior_value", "account_age_days"],
    policy="recommended_treatment",
    cluster="site_id",  # omit when rows are independent
)
```

## Limits

- The optimizer does not estimate benefits or prove causal identification.
- The objective assumes additive value across candidates. It does not model interference or
  interactions between treatment decisions.
- Group caps control treatment capacity by the supplied column. They do not establish fairness.
- Missing or non-finite estimates fail validation. They are not imputed or silently removed.
- Treatment costs must be non-negative. A candidate with zero or negative estimated net benefit
  is not selected.
- Solver success does not remove uncertainty in the estimated benefit inputs.

The implementation uses `scipy.optimize.milp` with HiGHS. It reports the solver's MIP gap when
available. The module raises an error if the solver does not report an optimum or returns a
solution that violates the budget, total capacity, or group capacity limits.

## Allocate with benefit uncertainty

`allocate_treatment_risk_adjusted` accepts joint bootstrap or posterior benefit draws instead of
one point estimate per candidate. Each row of `benefit_draws` is one draw, and each column matches
one candidate row. Keep all candidates in a draw together. This preserves estimated dependence
between candidate benefits when the optimizer scores portfolio downside.

The objective is a weighted blend of mean net benefit and empirical lower-tail conditional value
at risk (CVaR):

```text
(1 - risk_aversion) * mean(net benefit)
+ risk_aversion * mean(lowest tail_probability fraction of net benefit)
```

The optimizer uses the same budget, count, and optional group-cap constraints as the point-estimate
allocator. Costs are fixed and are subtracted in every draw. The reported CVaR uses fractional
weight at the boundary when the requested tail contains a non-integer number of draws.

```python
import numpy as np
import pandas as pd

from dsal.causal.allocation import allocate_treatment_risk_adjusted

candidates = pd.DataFrame(
    {"intervention_cost": [0.0, 0.0]},
    index=["volatile-option", "stable-option"],
)
joint_benefit_draws = np.array(
    [
        [100.0, 40.0],
        [0.0, 40.0],
    ]
)
plan = allocate_treatment_risk_adjusted(
    candidates,
    benefit_draws=joint_benefit_draws,
    treatment_cost="intervention_cost",
    budget=0.0,
    max_treated=1,
    risk_aversion=0.75,
    tail_probability=0.5,
)
print(plan.decisions)
print(plan.to_dict())
```

`risk_aversion=0` optimizes mean value and matches `allocate_treatment` when the draws all equal
the point estimates. `risk_aversion=1` optimizes only lower-tail CVaR. These are user-selected
trade-offs, not automatically calibrated risk preferences. The empirical CVaR is only as useful
as the benefit-draw procedure and its assumptions. It does not provide a guarantee about future
outcomes. Freeze the resulting policy and evaluate it on independent data with
`cross_fitted_policy_value` when its identification assumptions are credible.
