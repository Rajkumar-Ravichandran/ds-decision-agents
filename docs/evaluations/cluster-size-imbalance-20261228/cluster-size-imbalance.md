# Cluster-size imbalance for clustered AIPW

500 replicates per scenario; seed `20261229`.

Each profile keeps the mean cluster size at four. The profile sizes are assigned to clusters at random, then half of the clusters are assigned to treatment. The outcome has a constant ATE and an independent cluster shock. Total sample size stays fixed within each cluster count. The iid interval is a deliberately misspecified reference. The cluster interval uses grouped cross-fitting, CR1, and a t reference with clusters minus one degrees of freedom.

| Clusters | Profile | Sizes | Ratio | Method | Successful | Coverage | Wilson 95% | Bias | Mean width |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| 20 | equal | 4/4 | 1.0 | cluster_robust_standard_error | 500/500 | 0.946 (473/500) | 0.923–0.963 | 0.041 | 5.721 |
| 20 | equal | 4/4 | 1.0 | iid_standard_error | 500/500 | 0.650 (325/500) | 0.607–0.691 | 0.041 | 2.542 |
| 20 | moderate | 2/6 | 3.0 | cluster_robust_standard_error | 500/500 | 0.948 (474/500) | 0.925–0.964 | -0.017 | 6.227 |
| 20 | moderate | 2/6 | 3.0 | iid_standard_error | 500/500 | 0.618 (309/500) | 0.575–0.660 | -0.014 | 2.505 |
| 20 | severe | 1/7 | 7.0 | cluster_robust_standard_error | 500/500 | 0.942 (471/500) | 0.918–0.959 | 0.058 | 7.117 |
| 20 | severe | 1/7 | 7.0 | iid_standard_error | 500/500 | 0.544 (272/500) | 0.500–0.587 | 0.046 | 2.482 |
| 40 | equal | 4/4 | 1.0 | cluster_robust_standard_error | 500/500 | 0.946 (473/500) | 0.923–0.963 | 0.006 | 3.856 |
| 40 | equal | 4/4 | 1.0 | iid_standard_error | 500/500 | 0.670 (335/500) | 0.628–0.710 | 0.006 | 1.832 |
| 40 | moderate | 2/6 | 3.0 | cluster_robust_standard_error | 500/500 | 0.950 (475/500) | 0.927–0.966 | 0.047 | 4.254 |
| 40 | moderate | 2/6 | 3.0 | iid_standard_error | 500/500 | 0.608 (304/500) | 0.565–0.650 | 0.046 | 1.814 |
| 40 | severe | 1/7 | 7.0 | cluster_robust_standard_error | 500/500 | 0.948 (474/500) | 0.925–0.964 | -0.097 | 4.800 |
| 40 | severe | 1/7 | 7.0 | iid_standard_error | 500/500 | 0.556 (278/500) | 0.512–0.599 | -0.097 | 1.808 |
| 80 | equal | 4/4 | 1.0 | cluster_robust_standard_error | 500/500 | 0.966 (483/500) | 0.946–0.979 | -0.031 | 2.693 |
| 80 | equal | 4/4 | 1.0 | iid_standard_error | 500/500 | 0.684 (342/500) | 0.642–0.723 | -0.031 | 1.321 |
| 80 | moderate | 2/6 | 3.0 | cluster_robust_standard_error | 500/500 | 0.930 (465/500) | 0.904–0.949 | -0.042 | 2.977 |
| 80 | moderate | 2/6 | 3.0 | iid_standard_error | 500/500 | 0.592 (296/500) | 0.548–0.634 | -0.042 | 1.308 |
| 80 | severe | 1/7 | 7.0 | cluster_robust_standard_error | 500/500 | 0.956 (478/500) | 0.934–0.971 | 0.021 | 3.354 |
| 80 | severe | 1/7 | 7.0 | iid_standard_error | 500/500 | 0.576 (288/500) | 0.532–0.619 | 0.021 | 1.312 |
| 200 | equal | 4/4 | 1.0 | cluster_robust_standard_error | 500/500 | 0.944 (472/500) | 0.920–0.961 | -0.018 | 1.677 |
| 200 | equal | 4/4 | 1.0 | iid_standard_error | 500/500 | 0.682 (341/500) | 0.640–0.721 | -0.018 | 0.837 |
| 200 | moderate | 2/6 | 3.0 | cluster_robust_standard_error | 500/500 | 0.948 (474/500) | 0.925–0.964 | 0.008 | 1.882 |
| 200 | moderate | 2/6 | 3.0 | iid_standard_error | 500/500 | 0.618 (309/500) | 0.575–0.660 | 0.008 | 0.840 |
| 200 | severe | 1/7 | 7.0 | cluster_robust_standard_error | 500/500 | 0.944 (472/500) | 0.920–0.961 | 0.028 | 2.098 |
| 200 | severe | 1/7 | 7.0 | iid_standard_error | 500/500 | 0.548 (274/500) | 0.504–0.591 | 0.028 | 0.838 |

## Interpretation

Cluster-robust coverage ranged from 0.930 to 0.966. Pointwise Wilson 95% intervals included nominal 95% coverage in 11 of 12 scenarios.
The 80-cluster moderate profile had coverage 0.930 (465/500); its pointwise Wilson interval was 0.904–0.949.

## Limits

- Synthetic randomized data only; no confounding or nuisance-model stress test.
- Treatment effects are constant, so row-weighted and cluster-weighted ATEs are equal.
- Cluster sizes are balanced counts of two sizes; arbitrary size distributions are not tested.
- Coverage is conditional on successful estimates and describes these designs only.
- The cluster method uses grouped cross-fitting and CR1 with a t reference; no alternative small-sample correction is tested.
- Wilson intervals are pointwise and are not adjusted for the 12 scenario comparisons.
