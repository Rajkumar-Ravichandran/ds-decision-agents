# Finite-sample interval for a bounded cluster-average effect

`dsal.causal.randomization.bounded_cluster_ate_interval` gives a conservative
finite-sample confidence interval for the finite-population average treatment effect across
clusters. It allows treatment effects to vary across clusters.

## Assumptions

- A fixed number of clusters was assigned uniformly at random to treatment. All allocations with
  that treated-cluster count had equal probability.
- The outcome is summarized once per cluster. When the input has multiple rows per cluster, the
  function uses that cluster's arithmetic mean. The estimand gives each cluster equal weight.
- The supplied outcome bounds contain every cluster's potential outcome under treatment and under
  control. This includes outcomes that the experiment did not observe. The function can check the
  observed cluster means, but it cannot verify bounds for unobserved potential outcomes.
- There is no interference between clusters, and assignment does not change cluster membership.

The method does not support blocked or matched assignment, rerandomization, observational data,
or unequal assignment probabilities. For a difference-in-differences analysis, the outcome can be
the cluster-level post-minus-pre change, if the fixed-count random assignment and bounds apply to
those potential changes.

## Construction

Let each potential cluster outcome be in `[L, U]`, let `R = U - L`, and let `n1` and `n0` be the
treated and control cluster counts. Under complete randomization, the treated clusters are a
uniform sample without replacement from the fixed population of treated potential outcomes. The
control clusters are a uniform sample without replacement from the fixed population of control
potential outcomes. Hoeffding's sampling-without-replacement bound gives a two-sided deviation
radius

```text
e(n) = R * sqrt(log(4 / alpha) / (2 * n))
```

for each arm. A union bound gives total error probability at most `alpha`; independence between
the arm means is not required. The interval is the observed treated-minus-control cluster mean,
plus or minus `e(n1) + e(n0)`. The result is intersected with the logically possible effect range
`[L - U, U - L]`.

This is a valid, range-only construction under the stated design and outcome assumptions. It can
be much wider than a model-based interval. Narrow bounds need subject-matter support; using the
observed range alone does not establish bounds for missing potential outcomes.

## Example

```python
from dsal.causal.randomization import bounded_cluster_ate_interval

result = bounded_cluster_ate_interval(
    randomized_cluster_data,
    treatment="assigned",
    outcome="outcome",
    cluster="site_id",
    outcome_bounds=(0.0, 1.0),
    confidence_level=0.95,
)
print(result.to_dict())
```

For binary outcomes, `(0, 1)` is a natural bound. Continuous outcomes require bounds from the
outcome definition or other defensible external knowledge.

## Validation

The unit tests enumerate every fixed-count assignment in a small population with heterogeneous
potential effects. They check that the interval contains the known finite-population cluster
average effect for every assignment. This checks the implementation against exact finite
assignment spaces; it is not a substitute for the theorem or for validating real-world bounds.

## References

- Hoeffding, W. (1963). [Probability inequalities for sums of bounded random variables](https://doi.org/10.1080/01621459.1963.10500830). *Journal of the American Statistical Association*, 58(301), 13–30. The paper includes bounds for sampling without replacement from a finite population.
