# Few-treated-cluster AIPW coverage

1000 replicates per scenario; seed `20261228`.

Each replicate randomizes an exact number of clusters to treatment. All clusters have 4 rows, and every treated row has effect `2.0`. The shared cluster shock has SD `3.0`. Both methods use two-fold cross-fitting. The clustered method keeps each cluster in one fold; the iid method splits rows and is a deliberately misspecified reference. Coverage is scored against the known row-weighted ATE.

| Treated clusters | Control clusters | Method | Successful | Coverage | Wilson 95% | Bias | Mean interval width |
|---:|---:|---|---:|---:|---:|---:|---:|
| 2 | 18 | iid_standard_error | 1000/1000 | 0.487 (487/1000) | 0.456–0.518 | 0.063 | 3.334 |
| 2 | 18 | cluster_robust_standard_error | 1000/1000 | 0.850 (850/1000) | 0.827–0.871 | 0.063 | 10.710 |
| 4 | 16 | iid_standard_error | 1000/1000 | 0.619 (619/1000) | 0.588–0.649 | -0.047 | 3.049 |
| 4 | 16 | cluster_robust_standard_error | 1000/1000 | 0.927 (927/1000) | 0.909–0.942 | -0.047 | 7.624 |
| 10 | 10 | iid_standard_error | 1000/1000 | 0.645 (645/1000) | 0.615–0.674 | 0.018 | 2.569 |
| 10 | 10 | cluster_robust_standard_error | 1000/1000 | 0.955 (955/1000) | 0.940–0.966 | 0.018 | 5.845 |

## Limits

- Synthetic randomized data only; treatment is not confounded with cluster shocks.
- Cluster sizes and treatment effects are constant; this isolates treated-cluster count.
- The cluster method uses CR1 with a t reference and cluster-count minus one degrees of freedom.
- Coverage is conditional on successful estimates and does not validate other designs.
