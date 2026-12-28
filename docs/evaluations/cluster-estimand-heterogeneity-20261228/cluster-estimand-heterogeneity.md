# Clustered AIPW estimands with size-dependent effects

500 replicates per scenario; seed `20261228`.

The true cluster effect is `2 + 0.5 × cluster size`. Each profile has equal numbers of the two cluster sizes. The row-weighted ATE weights each cluster by its row count; the cluster-weighted ATE gives every cluster equal weight. AIPW coverage is scored against the row-weighted ATE because the estimator averages row-level scores. The report also shows bias against the cluster-weighted target to expose estimand mismatch.

| Clusters | Profile | Sizes | Row ATE | Cluster ATE | Difference | Method | Successful | Coverage of row ATE | Wilson 95% | Bias vs row ATE | Bias vs cluster ATE |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 20 | equal | 4/4 | 4.000 | 4.000 | 0.000 | cluster_robust_standard_error | 500/500 | 0.954 (477/500) | 0.932–0.969 | 0.007 | 0.007 |
| 20 | equal | 4/4 | 4.000 | 4.000 | 0.000 | iid_standard_error | 500/500 | 0.626 (313/500) | 0.583–0.667 | 0.007 | 0.007 |
| 20 | moderate | 2/6 | 4.500 | 4.000 | 0.500 | cluster_robust_standard_error | 500/500 | 0.958 (479/500) | 0.937–0.972 | -0.005 | 0.495 |
| 20 | moderate | 2/6 | 4.500 | 4.000 | 0.500 | iid_standard_error | 500/500 | 0.574 (287/500) | 0.530–0.617 | -0.005 | 0.495 |
| 20 | severe | 1/7 | 5.125 | 4.000 | 1.125 | cluster_robust_standard_error | 500/500 | 0.926 (463/500) | 0.900–0.946 | -0.056 | 1.069 |
| 20 | severe | 1/7 | 5.125 | 4.000 | 1.125 | iid_standard_error | 500/500 | 0.528 (264/500) | 0.484–0.571 | -0.064 | 1.061 |
| 40 | equal | 4/4 | 4.000 | 4.000 | 0.000 | cluster_robust_standard_error | 500/500 | 0.940 (470/500) | 0.916–0.958 | -0.092 | -0.092 |
| 40 | equal | 4/4 | 4.000 | 4.000 | 0.000 | iid_standard_error | 500/500 | 0.672 (336/500) | 0.630–0.712 | -0.092 | -0.092 |
| 40 | moderate | 2/6 | 4.500 | 4.000 | 0.500 | cluster_robust_standard_error | 500/500 | 0.952 (476/500) | 0.930–0.968 | -0.047 | 0.453 |
| 40 | moderate | 2/6 | 4.500 | 4.000 | 0.500 | iid_standard_error | 500/500 | 0.646 (323/500) | 0.603–0.687 | -0.045 | 0.455 |
| 40 | severe | 1/7 | 5.125 | 4.000 | 1.125 | cluster_robust_standard_error | 500/500 | 0.946 (473/500) | 0.923–0.963 | 0.051 | 1.176 |
| 40 | severe | 1/7 | 5.125 | 4.000 | 1.125 | iid_standard_error | 500/500 | 0.578 (289/500) | 0.534–0.621 | 0.045 | 1.170 |
| 80 | equal | 4/4 | 4.000 | 4.000 | 0.000 | cluster_robust_standard_error | 500/500 | 0.938 (469/500) | 0.913–0.956 | 0.044 | 0.044 |
| 80 | equal | 4/4 | 4.000 | 4.000 | 0.000 | iid_standard_error | 500/500 | 0.682 (341/500) | 0.640–0.721 | 0.044 | 0.044 |
| 80 | moderate | 2/6 | 4.500 | 4.000 | 0.500 | cluster_robust_standard_error | 500/500 | 0.948 (474/500) | 0.925–0.964 | 0.024 | 0.524 |
| 80 | moderate | 2/6 | 4.500 | 4.000 | 0.500 | iid_standard_error | 500/500 | 0.638 (319/500) | 0.595–0.679 | 0.025 | 0.525 |
| 80 | severe | 1/7 | 5.125 | 4.000 | 1.125 | cluster_robust_standard_error | 500/500 | 0.968 (484/500) | 0.949–0.980 | 0.035 | 1.160 |
| 80 | severe | 1/7 | 5.125 | 4.000 | 1.125 | iid_standard_error | 500/500 | 0.598 (299/500) | 0.554–0.640 | 0.035 | 1.160 |
| 200 | equal | 4/4 | 4.000 | 4.000 | 0.000 | cluster_robust_standard_error | 500/500 | 0.950 (475/500) | 0.927–0.966 | -0.023 | -0.023 |
| 200 | equal | 4/4 | 4.000 | 4.000 | 0.000 | iid_standard_error | 500/500 | 0.654 (327/500) | 0.611–0.694 | -0.023 | -0.023 |
| 200 | moderate | 2/6 | 4.500 | 4.000 | 0.500 | cluster_robust_standard_error | 500/500 | 0.944 (472/500) | 0.920–0.961 | -0.007 | 0.493 |
| 200 | moderate | 2/6 | 4.500 | 4.000 | 0.500 | iid_standard_error | 500/500 | 0.646 (323/500) | 0.603–0.687 | -0.007 | 0.493 |
| 200 | severe | 1/7 | 5.125 | 4.000 | 1.125 | cluster_robust_standard_error | 500/500 | 0.932 (466/500) | 0.906–0.951 | -0.007 | 1.118 |
| 200 | severe | 1/7 | 5.125 | 4.000 | 1.125 | iid_standard_error | 500/500 | 0.570 (285/500) | 0.526–0.613 | -0.007 | 1.118 |

## Interpretation

Cluster-robust coverage ranged from 0.926 to 0.968. Pointwise Wilson 95% intervals included nominal 95% coverage in 11 of 12 scenarios.
The 20-cluster severe profile had coverage 0.926 (463/500); its pointwise Wilson interval was 0.900–0.946.

## Limits

- Synthetic randomized data only; no confounding or nuisance-model stress test.
- Effects depend only on the two fixed cluster-size values in each profile.
- Each profile has equal numbers of small and large clusters; arbitrary size distributions are not tested.
- Coverage is conditional on successful estimates and is not adjusted across scenarios.
- The cluster method uses grouped cross-fitting and CR1 with a t reference; no alternative small-sample correction is tested.
