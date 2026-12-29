# Exact randomization tests for cluster trials

`complete_randomization_test` enumerates assignments from a two-arm cluster-randomized design.
Use it when the number of allowed assignments is small enough to enumerate and the recorded
assignment follows complete randomization or fixed treated-cluster counts within blocks.

## Select the target

The default, `estimand="cluster_average"`, gives equal weight to each cluster. It is useful when
the target is the average effect across clusters. Under blocked assignment, block-specific
differences are weighted by each block's cluster count.

For unequal cluster sizes, use `estimand="participant_average"` when the target is the average
effect across the observed participants. For cluster `j`, let `m_j` be its observed size, `Ybar_j`
its observed outcome mean, and `pi_j` its probability of treatment under the design. The statistic
is the Horvitz-Thompson estimator:

```text
1 / N * sum_j [ Z_j * m_j * Ybar_j / pi_j
              - (1 - Z_j) * m_j * Ybar_j / (1 - pi_j) ]
```

`N` is the total number of observed participants. Without blocks, `pi_j` is the treated-cluster
count divided by the total cluster count. With blocks, `pi_j` is the treated-cluster count divided
by the cluster count in that block. The estimator is design-unbiased for the participant-average
effect when those probabilities match the assignment mechanism and cluster sizes describe the
target participant population. The result reports the minimum and maximum assignment probability
used by the statistic.

## Example

Use the participant-weighted statistic for a site-randomized trial with unequal site sizes:

```python
from dsal.abtest.stats_tools import complete_randomization_test

result = complete_randomization_test(
    data,
    outcome="conversion_value",
    cluster="site_id",
    treatment="arm",
    estimand="participant_average",
    treatment_arm="treatment",
)
```

The function recognizes the standard string labels `control` and `treatment`, and numeric labels
`0` and `1`. Set `treatment_arm` for other labels. This keeps the reported effect direction clear.
For blocked assignment, also pass the block column:

```python
result = complete_randomization_test(
    data,
    outcome="conversion_value",
    cluster="site_id",
    treatment="arm",
    block="region",
    estimand="participant_average",
    treatment_arm="treatment",
)
```

## Interpretation and limits

The reported exact Fisher p-value tests the sharp null that treatment has no effect for any
participant. It does not test only a zero average effect and does not produce a confidence
interval. The participant-average Horvitz-Thompson estimate can be variable when treatment
probabilities are small. The exact enumeration limit still applies.

Use this method only when clusters were assigned with the stated complete or blocked design.
It does not support paired, rerandomized, or unequal-probability assignment. It assumes each
cluster's participant count represents the target population and is not changed by treatment.
If treatment can change enrollment or observation counts, define the target population and
intercurrent-event strategy first. Do not use observed post-treatment cluster sizes as if they
were fixed pre-treatment weights.

Cluster-average and participant-average effects can differ when effect sizes vary with cluster
size. The distinction is an estimand choice, not a correction that makes one method universally
better. See the [CRT estimands framework](https://www.bmj.com/content/393/bmj-2025-089050.long)
and the [review of methods for unequal cluster sizes](https://pmc.ncbi.nlm.nih.gov/articles/PMC8320970/).

Tests enumerate every allowed assignment for synthetic unequal-size designs. They check the
participant-average estimator's design expectation, the exact p-value's super-uniform behavior
under a sharp null, and block-specific assignment probabilities. These checks verify the
implementation for the tested designs. They do not establish performance for other assignment
mechanisms or outcome structures.
