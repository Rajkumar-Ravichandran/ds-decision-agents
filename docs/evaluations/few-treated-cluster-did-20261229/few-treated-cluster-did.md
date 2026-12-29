# Few-treated-cluster DiD interval study

1000 replicates per scenario; seed `20261229`.
The panel has four periods, with two pre-treatment and two post-treatment periods. Each
assignment cluster is one panel unit. Treatment is assigned to an exact number of clusters.
The true constant effect is `2.0`. Cluster trend SD is
`2.0` and observation-noise SD is
`1.0`.

| Clusters | Treated | Controls | Method | Coverage | Wilson 95% | Mean error | Mean width |
|---:|---:|---:|---|---:|---|---:|---:|
| 20 | 2 | 18 | `normal_1.96` | 0.776 (776/1000) | 0.749–0.801 | 0.082 | 9.613 |
| 20 | 2 | 18 | `t_clusters_minus_1` | 0.804 (804/1000) | 0.778–0.827 | 0.082 | 10.266 |
| 20 | 4 | 16 | `normal_1.96` | 0.917 (917/1000) | 0.898–0.933 | -0.068 | 9.287 |
| 20 | 4 | 16 | `t_clusters_minus_1` | 0.933 (933/1000) | 0.916–0.947 | -0.068 | 9.918 |
| 20 | 10 | 10 | `normal_1.96` | 0.959 (959/1000) | 0.945–0.970 | -0.080 | 8.181 |
| 20 | 10 | 10 | `t_clusters_minus_1` | 0.963 (963/1000) | 0.949–0.973 | -0.080 | 8.736 |
| 40 | 2 | 38 | `normal_1.96` | 0.720 (720/1000) | 0.691–0.747 | 0.001 | 8.518 |
| 40 | 2 | 38 | `t_clusters_minus_1` | 0.733 (733/1000) | 0.705–0.759 | 0.001 | 8.791 |
| 40 | 8 | 32 | `normal_1.96` | 0.960 (960/1000) | 0.946–0.970 | -0.010 | 7.019 |
| 40 | 8 | 32 | `t_clusters_minus_1` | 0.965 (965/1000) | 0.952–0.975 | -0.010 | 7.243 |
| 40 | 20 | 20 | `normal_1.96` | 0.980 (980/1000) | 0.969–0.987 | 0.061 | 5.838 |
| 40 | 20 | 20 | `t_clusters_minus_1` | 0.983 (983/1000) | 0.973–0.989 | 0.061 | 6.025 |

## Exact randomization test

This test is included only when every fixed-count assignment can be enumerated.
The rate is non-rejection of the known true sharp effect. It is test size, not power.

| Clusters | Treated | Assignments | Non-rejection | Wilson 95% | Mean p-value |
|---:|---:|---:|---:|---|---:|
| 20 | 2 | 190 | 0.955 (955/1000) | 0.940–0.966 | 0.484 |
| 20 | 4 | 4845 | 0.945 (945/1000) | 0.929–0.958 | 0.501 |
| 40 | 2 | 780 | 0.950 (950/1000) | 0.935–0.962 | 0.502 |

The normal interval uses the current CR1 standard error with a 1.96 critical value.
The t interval uses the same standard error with `t(G − 1)`. Wilson intervals show
Monte Carlo uncertainty for coverage.

## Limits

- Synthetic balanced panels only; each assignment cluster is one panel unit.
- Treatment effects are constant. Cluster-specific linear trend shocks are independent of randomized assignment.
- This does not compare CR2 or wild cluster bootstrap methods.
- The exact randomization test applies only to the simulated fixed-count assignment and sharp constant-effect null.
- Results apply to this data-generating process and do not set a universal cluster threshold.
