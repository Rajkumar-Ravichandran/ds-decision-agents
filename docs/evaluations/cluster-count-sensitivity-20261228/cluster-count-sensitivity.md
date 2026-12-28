# Cluster-count sensitivity for clustered AIPW

1000 replicates per cluster count; 4 rows per cluster; seed `20261228`.

The data-generating process and estimator settings stay fixed. Only the number of independent randomized clusters changes. The cluster method uses grouped cross-fitting, CR1 standard errors, and a t reference with cluster-count minus one degrees of freedom. The iid method is included as a misspecified reference because rows share a cluster shock.

| Clusters | Method | Successful | Coverage | Wilson 95% | Mean interval width |
|---:|---|---:|---:|---:|---:|
| 20 | iid_standard_error | 1000/1000 | 0.645 (645/1000) | 0.615–0.674 | 2.537 |
| 20 | cluster_robust_standard_error | 1000/1000 | 0.961 (961/1000) | 0.947–0.971 | 5.707 |
| 40 | iid_standard_error | 1000/1000 | 0.668 (668/1000) | 0.638–0.696 | 1.840 |
| 40 | cluster_robust_standard_error | 1000/1000 | 0.951 (951/1000) | 0.936–0.963 | 3.870 |
| 80 | iid_standard_error | 1000/1000 | 0.661 (661/1000) | 0.631–0.690 | 1.318 |
| 80 | cluster_robust_standard_error | 1000/1000 | 0.939 (939/1000) | 0.922–0.952 | 2.690 |
| 200 | iid_standard_error | 1000/1000 | 0.691 (691/1000) | 0.662–0.719 | 0.839 |
| 200 | cluster_robust_standard_error | 1000/1000 | 0.959 (959/1000) | 0.945–0.970 | 1.682 |

## Limits

- Synthetic randomized data only; no confounding or nuisance-model stress test.
- Cluster sizes are equal, so row-weighted and cluster-weighted effects are equal.
- Each cluster count uses a separate deterministic seed stream.
- Monte Carlo coverage describes this design and does not validate other data-generating processes.
- This is a coverage stress test, not evidence that CR1 with a t reference is valid for every small-cluster design.
- It does not test unequal cluster sizes, cluster-level confounding, few treated clusters with severe imbalance, or alternative small-sample corrections.
