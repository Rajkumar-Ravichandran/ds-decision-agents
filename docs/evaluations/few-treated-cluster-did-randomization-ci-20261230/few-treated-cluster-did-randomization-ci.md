# Few-treated-cluster DiD interval study

1000 replicates per scenario; seed `20261230`.
The panel has four periods, with two pre-treatment and two post-treatment periods. Each
assignment cluster is one panel unit. Treatment is assigned to an exact number of clusters.
The true constant effect is `2.0`. Cluster trend SD is
`2.0` and observation-noise SD is
`1.0`.

| Clusters | Treated | Controls | Method | Coverage | Wilson 95% | Mean error | Mean width |
|---:|---:|---:|---|---:|---|---:|---:|
| 20 | 2 | 18 | `normal_1.96` | 0.785 (785/1000) | 0.758–0.809 | 0.010 | 9.412 |
| 20 | 2 | 18 | `t_clusters_minus_1` | 0.809 (809/1000) | 0.783–0.832 | 0.010 | 10.051 |
| 20 | 2 | 18 | `jackknife_t_clusters_minus_1` | 0.865 (865/1000) | 0.842–0.885 | 0.010 | 14.233 |
| 20 | 4 | 16 | `normal_1.96` | 0.918 (918/1000) | 0.899–0.933 | -0.066 | 9.407 |
| 20 | 4 | 16 | `t_clusters_minus_1` | 0.933 (933/1000) | 0.916–0.947 | -0.066 | 10.046 |
| 20 | 4 | 16 | `jackknife_t_clusters_minus_1` | 0.926 (926/1000) | 0.908–0.941 | -0.066 | 10.150 |
| 20 | 10 | 10 | `normal_1.96` | 0.970 (970/1000) | 0.957–0.979 | 0.015 | 8.272 |
| 20 | 10 | 10 | `t_clusters_minus_1` | 0.979 (979/1000) | 0.968–0.986 | 0.015 | 8.834 |
| 20 | 10 | 10 | `jackknife_t_clusters_minus_1` | 0.957 (957/1000) | 0.943–0.968 | 0.015 | 7.851 |
| 40 | 2 | 38 | `normal_1.96` | 0.723 (723/1000) | 0.694–0.750 | -0.021 | 8.483 |
| 40 | 2 | 38 | `t_clusters_minus_1` | 0.737 (737/1000) | 0.709–0.763 | -0.021 | 8.755 |
| 40 | 2 | 38 | `jackknife_t_clusters_minus_1` | 0.819 (819/1000) | 0.794–0.842 | -0.021 | 13.485 |
| 40 | 8 | 32 | `normal_1.96` | 0.948 (948/1000) | 0.932–0.960 | -0.022 | 6.984 |
| 40 | 8 | 32 | `t_clusters_minus_1` | 0.953 (953/1000) | 0.938–0.964 | -0.022 | 7.207 |
| 40 | 8 | 32 | `jackknife_t_clusters_minus_1` | 0.937 (937/1000) | 0.920–0.950 | -0.022 | 6.709 |
| 40 | 20 | 20 | `normal_1.96` | 0.961 (961/1000) | 0.947–0.971 | -0.026 | 5.872 |
| 40 | 20 | 20 | `t_clusters_minus_1` | 0.970 (970/1000) | 0.957–0.979 | -0.026 | 6.060 |
| 40 | 20 | 20 | `jackknife_t_clusters_minus_1` | 0.941 (941/1000) | 0.925–0.954 | -0.026 | 5.312 |

## Exact randomization test

This test is included only when every fixed-count assignment can be enumerated.
The rate is non-rejection of the known true sharp effect. It is test size, not power.

| Clusters | Treated | Assignments | Non-rejection | Wilson 95% | Mean p-value |
|---:|---:|---:|---:|---|---:|
| 20 | 2 | 190 | 0.954 (954/1000) | 0.939–0.965 | 0.509 |
| 20 | 4 | 4845 | 0.953 (953/1000) | 0.938–0.964 | 0.487 |
| 40 | 2 | 780 | 0.947 (947/1000) | 0.931–0.959 | 0.492 |

## Exact randomization confidence sets

Each set inverts the two-sided exact test over the constant additive-effect null.
The reported interval is the convex hull of accepted values. A disconnected set has
a conservative hull; the component count makes that visible.

| Clusters | Treated | Assignments | Coverage | Wilson 95% | Mean hull width | Mean components |
|---:|---:|---:|---:|---|---:|---:|
| 20 | 2 | 190 | 0.954 (954/1000) | 0.939–0.965 | 12.911 | 1.000 |
| 20 | 4 | 4845 | 0.953 (953/1000) | 0.938–0.964 | 9.651 | 1.000 |
| 40 | 2 | 780 | 0.947 (947/1000) | 0.931–0.959 | 12.081 | 1.000 |

The normal interval uses the current CR1 standard error with a 1.96 critical value.
The CR1 t interval uses the same standard error with `t(G − 1)`. The jackknife interval
uses a delete-one-cluster standard error with the same t critical value. Wilson intervals
show Monte Carlo uncertainty for coverage.

## Limits

- Synthetic balanced panels only; each assignment cluster is one panel unit.
- Treatment effects are constant. Cluster-specific linear trend shocks are independent of randomized assignment.
- The jackknife comparison uses delete-one-cluster estimates of the balanced two-group change-score contrast; it is not a general correction for few treated clusters.
- This does not compare CR2 or wild cluster bootstrap methods.
- The exact randomization test applies only to the simulated fixed-count assignment and sharp constant-effect null.
- The exact randomization confidence set inverts that sharp-null test; its reported convex hull is conservative if the accepted set is disconnected.
- Results apply to this data-generating process and do not set a universal cluster threshold.
