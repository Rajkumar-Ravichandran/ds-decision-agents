# Clustered AIPW inference simulation

Seed `20261227`, `100` replicates, `200` randomized clusters, and `4` rows per cluster.

The simulation assigns half the clusters to each treatment arm. Every row in a cluster shares a random shock with SD `3.0`. The true ATE is `2.0`. Equal cluster sizes make the row-weighted and cluster-weighted effects equal. The comparison changes only the standard error and fold assignment. The iid method treats repeated rows as independent. The cluster method keeps each cluster in one cross-fitting fold and uses a CR1 standard error with a t reference distribution. Bias, RMSE, mean standard error, interval width, and CI coverage are conditional on successful fits. The successful-and-covered rate uses all attempts and is not standard CI coverage. Wilson 95% intervals show Monte Carlo uncertainty.

| Inference | Success | Failures | Conditional CI coverage | Wilson 95% | Successful and covered (not standard CI coverage) | Bias | RMSE | Mean SE | Mean interval width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iid_standard_error | 100/100 | 0/100 (0.000) | 0.630 (63/100) | 0.532–0.718 | 0.630 | -0.025 | 0.451 | 0.214 | 0.837 |
| cluster_robust_standard_error | 100/100 | 0/100 (0.000) | 0.940 (94/100) | 0.875–0.972 | 0.940 | -0.025 | 0.451 | 0.425 | 1.677 |

## Limits

- Synthetic randomized data only; no confounding or nuisance-model stress test.
- The iid method is intentionally misspecified because rows within clusters share shocks.
- The cluster method uses grouped cross-fitting and CR1 standard errors with a t reference.
- Results do not establish finite-sample coverage for few clusters, unequal cluster sizes, or observational studies.
