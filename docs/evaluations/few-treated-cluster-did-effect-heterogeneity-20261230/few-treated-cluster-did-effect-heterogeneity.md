# Few-treated-cluster DiD under heterogeneous effects

1000 replicates per scenario; seed `20261231`.
Cluster effects use a normal distribution with mean 2.0 and SD 5.0. Each panel has four periods,
with two pre-treatment and two post-treatment periods. Assignment fixes the treated cluster count.
The target is the finite-population average cluster effect in each replicate.

## Conventional interval coverage

Coverage is against the finite-population average effect. Wilson intervals show Monte Carlo
uncertainty. These results are conditional on this synthetic design.

| Clusters | Treated | Controls | Method | Coverage | Wilson 95% | Mean error | Mean width |
|---:|---:|---:|---|---:|---|---:|---:|
| 20 | 2 | 18 | `normal_1.96` | 0.729 (729/1000) | 0.701–0.756 | 0.073 | 13.255 |
| 20 | 2 | 18 | `t_clusters_minus_1` | 0.748 (748/1000) | 0.720–0.774 | 0.073 | 14.154 |
| 20 | 2 | 18 | `jackknife_t_clusters_minus_1` | 0.825 (825/1000) | 0.800–0.847 | 0.073 | 21.170 |
| 20 | 4 | 16 | `normal_1.96` | 0.915 (915/1000) | 0.896–0.931 | -0.077 | 13.190 |
| 20 | 4 | 16 | `t_clusters_minus_1` | 0.929 (929/1000) | 0.911–0.943 | -0.077 | 14.085 |
| 20 | 4 | 16 | `jackknife_t_clusters_minus_1` | 0.933 (933/1000) | 0.916–0.947 | -0.077 | 14.609 |
| 20 | 10 | 10 | `normal_1.96` | 0.977 (977/1000) | 0.966–0.985 | 0.055 | 10.790 |
| 20 | 10 | 10 | `t_clusters_minus_1` | 0.987 (987/1000) | 0.978–0.992 | 0.055 | 11.522 |
| 20 | 10 | 10 | `jackknife_t_clusters_minus_1` | 0.971 (971/1000) | 0.959–0.980 | 0.055 | 10.240 |
| 40 | 2 | 38 | `normal_1.96` | 0.689 (689/1000) | 0.660–0.717 | -0.184 | 12.317 |
| 40 | 2 | 38 | `t_clusters_minus_1` | 0.698 (698/1000) | 0.669–0.726 | -0.184 | 12.711 |
| 40 | 2 | 38 | `jackknife_t_clusters_minus_1` | 0.805 (805/1000) | 0.779–0.828 | -0.184 | 20.333 |
| 40 | 8 | 32 | `normal_1.96` | 0.963 (963/1000) | 0.949–0.973 | 0.037 | 10.167 |
| 40 | 8 | 32 | `t_clusters_minus_1` | 0.968 (968/1000) | 0.955–0.977 | 0.037 | 10.492 |
| 40 | 8 | 32 | `jackknife_t_clusters_minus_1` | 0.959 (959/1000) | 0.945–0.970 | 0.037 | 9.880 |
| 40 | 20 | 20 | `normal_1.96` | 0.985 (985/1000) | 0.975–0.991 | -0.079 | 7.685 |
| 40 | 20 | 20 | `t_clusters_minus_1` | 0.988 (988/1000) | 0.979–0.993 | -0.079 | 7.931 |
| 40 | 20 | 20 | `jackknife_t_clusters_minus_1` | 0.973 (973/1000) | 0.961–0.981 | -0.079 | 6.953 |

## Constant-effect randomization interval diagnostic

The interval inverts a sharp constant-additive-effect null. Under heterogeneous effects,
its empirical coverage below is a stress-test diagnostic against the average effect; it
does not have a nominal coverage guarantee for that estimand.

| Clusters | Treated | Assignments | Coverage vs. finite-population ATE | Wilson 95% | Mean finite hull width | Unbounded sets | Mean components |
|---:|---:|---:|---:|---|---:|---:|---:|
| 20 | 2 | 190 | 0.843 (843/1000) | 0.819–0.864 | 13.770 | 0 | 1.000 |
| 20 | 4 | 4845 | 0.898 (898/1000) | 0.878–0.915 | 10.618 | 0 | 1.000 |
| 40 | 2 | 780 | 0.830 (830/1000) | 0.805–0.852 | 12.429 | 0 | 1.000 |

## Limits

- Synthetic balanced panels only; each assignment cluster is one panel unit.
- Treatment effects vary by cluster and are independent of randomized assignment.
- The sharp-null randomization interval does not provide nominal coverage for the finite-population average under heterogeneous effects.
- The jackknife interval is not a general correction for few treated clusters.
- This study does not compare CR2, wild cluster bootstrap, or weak-null randomization methods.
- Results apply only to the specified data-generating process and do not set a universal cluster threshold.
