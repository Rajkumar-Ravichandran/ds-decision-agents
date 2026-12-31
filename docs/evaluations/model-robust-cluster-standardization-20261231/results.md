# Model-robust cluster standardization simulation

200 replicates; 40 clusters per replicate; seed `20261231`.

The simulation links cluster size to a baseline variable and makes treatment effects vary with both baseline and size. The working outcome model is additive and omits these nonlinear and interaction terms. Both methods use delete-one-cluster jackknife t intervals. This is one controlled simulation, not broad validation.

| Estimand | Method | Successful | Failures | Bias | RMSE | Coverage | Mean interval width |
|---|---|---:|---:|---:|---:|---:|---:|
| cluster_average | unadjusted | 200 | 0 | 0.051 | 1.133 | 0.970 | 4.790 |
| cluster_average | model_robust | 200 | 0 | 0.081 | 0.847 | 0.950 | 3.570 |
| individual_average | unadjusted | 200 | 0 | 0.002 | 1.517 | 0.965 | 6.259 |
| individual_average | model_robust | 200 | 0 | 0.014 | 0.939 | 0.955 | 4.055 |

## Protocol

- Seed: 20261231.
- Replicates: 200.
- Clusters: 40.
- Assignment: independent Bernoulli(0.5) at cluster level.
- Cluster sizes: 2 or 8, with probability of size 8 increasing with baseline.
- Baseline mean: 2 + 2*x + 1.5*x^2 plus shared cluster noise.
- Treatment effect: 1 + 0.8*x + 0.2*cluster_size.
- Working model: additive cluster-mean OLS on treatment and baseline; omits nonlinear baseline and treatment interaction.
- Truth: finite-population average of the generated cluster effects, equally or size weighted.

## Limits

- One synthetic data-generating process; not evidence for all assignment designs.
- The jackknife t interval is an approximation, not an exact finite-sample interval.
- Successful-run coverage is reported with failure counts; failures are not silently dropped.
