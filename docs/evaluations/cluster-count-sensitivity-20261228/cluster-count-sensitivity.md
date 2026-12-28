# Cluster-count sensitivity for clustered AIPW

100 replicates per cluster count; 4 rows per cluster; seed `20261228`.

The data-generating process and estimator settings stay fixed. Only the number of independent randomized clusters changes. The cluster method uses grouped cross-fitting, CR1 standard errors, and a t reference with cluster-count minus one degrees of freedom. The iid method is included as a misspecified reference because rows share a cluster shock.

| Clusters | Method | Successful | Coverage | Wilson 95% | Mean interval width |
|---:|---|---:|---:|---:|---:|
| 20 | iid_standard_error | 100/100 | 0.630 (63/100) | 0.532–0.718 | 2.508 |
| 20 | cluster_robust_standard_error | 100/100 | 0.980 (98/100) | 0.930–0.994 | 5.655 |
| 40 | iid_standard_error | 100/100 | 0.640 (64/100) | 0.542–0.727 | 1.851 |
| 40 | cluster_robust_standard_error | 100/100 | 0.880 (88/100) | 0.802–0.930 | 3.896 |
| 80 | iid_standard_error | 100/100 | 0.660 (66/100) | 0.563–0.745 | 1.339 |
| 80 | cluster_robust_standard_error | 100/100 | 0.950 (95/100) | 0.888–0.978 | 2.736 |
| 200 | iid_standard_error | 100/100 | 0.670 (67/100) | 0.573–0.754 | 0.845 |
| 200 | cluster_robust_standard_error | 100/100 | 0.980 (98/100) | 0.930–0.994 | 1.693 |

## Limits

- Synthetic randomized data only; no confounding or nuisance-model stress test.
- Cluster sizes are equal, so row-weighted and cluster-weighted effects are equal.
- Each cluster count uses a separate deterministic seed stream.
- Monte Carlo coverage describes this design and does not validate other data-generating processes.
- This is a coverage stress test, not evidence that CR1 with a t reference is valid for every small-cluster design.
- It does not test unequal cluster sizes, cluster-level confounding, few treated clusters with severe imbalance, or alternative small-sample corrections.
