# Cluster-randomized power planning

Use `decide abtest-cluster-plan` when a two-arm experiment assigns whole sites, classrooms, regions,
or other clusters. The command estimates the number of clusters and participants needed per arm.
It uses no model or external service.

```bash
decide abtest-cluster-plan \
  --baseline-mean 50 \
  --sd 10 \
  --mde-relative 0.10 \
  --cluster-size 12 \
  --icc 0.10 \
  --alpha 0.05 \
  --power 0.80
```

Compare a plausible range of cluster sizes and ICC values with one bounded scenario grid:

```bash
decide abtest-cluster-sensitivity \
  --baseline-mean 50 \
  --sd 10 \
  --mde-relative 0.10 \
  --cluster-sizes 8,12,24 \
  --iccs 0.02,0.10,0.20
```

The command evaluates each cluster-size and ICC pair. It reports required clusters per arm and
total participants for each scenario. It also identifies the feasible scenario with the largest
required cluster count and the feasible scenario with the smallest total participant count. Each
input list accepts one through ten unique values. If one scenario exceeds the planning limit, the
report keeps the other results and marks that scenario as infeasible. If every scenario exceeds the
limit, the command returns an error. This grid supports sensitivity review. It does not assign
probabilities to ICC values or choose the design for you.

Inputs:

- `baseline-mean` is the expected control mean. It must not be zero because the effect is relative.
- `sd` is the individual-level standard deviation of the continuous outcome.
- `mde-relative` is the smallest relative difference to detect. For example, `0.10` means 10%.
- `cluster-size` is the fixed number of completed participants in every cluster.
- `icc` is the within-cluster intraclass correlation from 0 through 1.
- `alpha` is the two-sided type-I error rate. `power` is the target power.

The planner computes the variance of a cluster mean as
`sd² × [ICC + (1 − ICC) / cluster_size]`. It then finds the smallest integer number of clusters per
arm whose noncentral-t power reaches the target. The planned test is a pooled equal-variance t test
with `2 × clusters_per_arm − 2` degrees of freedom. It has the same unweighted difference in mean
cluster outcomes estimand as `cluster_randomized_ttest`, which uses Welch's t test for analysis.

The calculation assumes equal cluster sizes, equal allocation, independent clusters, a continuous
outcome, a common variance, a known ICC, no attrition, and approximately normal cluster means. It
does not support unequal cluster sizes, matched pairs, blocked allocation, stepped-wedge designs,
covariate adjustment, binary-outcome-specific methods, or multiple-testing adjustment. It does not
estimate ICC from data. Use a justified ICC range and compare plans before you choose a design.
Increase the requested cluster size or cluster count to allow for expected missing outcomes. Do not
treat this planning result as a guarantee that an experiment will reach its target power.

The standard design-effect expression is reported for interpretation. The cluster-mean variance and
noncentral-t calculation determine the returned cluster count. The result includes the achieved
power at that count and the power at one fewer cluster is strictly below the target, except when the
minimum of two clusters per arm already reaches it.

The method follows the standard design-effect treatment of within-cluster correlation and uses a
small-sample t reference for the stated cluster-mean analysis. See the [CONSORT cluster-randomized
trial extension](https://pmc.ncbi.nlm.nih.gov/articles/PMC381234/) and the [cluster-trial sample-size
tutorial](https://pmc.ncbi.nlm.nih.gov/articles/PMC8009809/). The cited design-effect method is not a
substitute for methods for other cluster designs.
