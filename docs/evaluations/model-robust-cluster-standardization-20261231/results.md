# Model-robust cluster standardization simulation

200 replicates; 40 clusters per replicate; seed `20261231`.

The simulation links cluster size to a baseline variable and makes treatment effects vary with both baseline and size. It tests balanced assignment and a known probability that is higher for clusters with positive baseline. The working outcome model is additive and omits nonlinear and interaction terms. Both methods use delete-one-cluster jackknife t intervals. Point-estimate bias and RMSE include estimates with degenerate inference; coverage and interval width use valid intervals only. This is one controlled simulation, not broad validation.

| Assignment | Estimand | Method | Estimates | Estimate failures | Valid intervals | Degenerate inference | Bias | RMSE | Coverage | Wilson 95% interval | Mean interval width |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| balanced | cluster_average | unadjusted | 200 | 0 | 200 | 0 | 0.004 | 1.074 | 0.975 | 0.943–0.989 | 4.739 |
| balanced | cluster_average | model_robust | 200 | 0 | 200 | 0 | 0.038 | 0.705 | 0.990 | 0.964–0.997 | 3.555 |
| balanced | individual_average | unadjusted | 200 | 0 | 200 | 0 | -0.043 | 1.460 | 0.960 | 0.923–0.980 | 6.192 |
| balanced | individual_average | model_robust | 200 | 0 | 200 | 0 | -0.014 | 0.862 | 0.965 | 0.930–0.983 | 4.033 |
| baseline_linked | cluster_average | unadjusted | 200 | 0 | 200 | 0 | 1.894 | 2.241 | 0.640 | 0.571–0.703 | 4.722 |
| baseline_linked | cluster_average | model_robust | 200 | 0 | 200 | 0 | -0.140 | 1.011 | 0.980 | 0.950–0.992 | 4.111 |
| baseline_linked | individual_average | unadjusted | 200 | 0 | 200 | 0 | 1.935 | 2.467 | 0.675 | 0.607–0.736 | 5.936 |
| baseline_linked | individual_average | model_robust | 200 | 0 | 200 | 0 | -0.157 | 1.166 | 0.950 | 0.910–0.973 | 4.596 |

## Protocol

- Seed: 20261231.
- Replicates: 200.
- Clusters: 40.
- Assignment profiles:
  - balanced: independent Bernoulli(0.5) at cluster level.
  - baseline_linked: independent Bernoulli with known probability 0.75 when baseline >= 0 and 0.25 otherwise.
- Cluster sizes: 2 or 8, with probability of size 8 increasing with baseline.
- Cluster size timing: fixed before assignment and supplied as the individual-average target weight.
- Baseline mean: 2 + 2*x + 1.5*x^2 plus shared cluster noise.
- Treatment effect: 1 + 0.8*x + 0.2*cluster_size.
- Working model: additive cluster-mean OLS on treatment and baseline; omits nonlinear baseline and treatment interaction.
- Truth: finite-population average of the generated cluster effects, equally or size weighted.

## Limits

- One synthetic data-generating process and two assignment profiles; not evidence for all assignment designs.
- The jackknife t interval is an approximation, not an exact finite-sample interval.
- Bias and RMSE use every successful point estimate. Coverage uses only valid intervals; estimation failures and degenerate inference are counted separately.
