# Clustered AIPW under observed confounding

500 replicates per design; seed `20261229`.

Treatment is assigned at cluster level. The pre-treatment covariate `z` predicts both treatment and outcome. The adjusted estimator uses only linear `z`; scenario terms set whether that model is correct. The unadjusted estimator omits `z`. Both use grouped cross-fitting and CR1 cluster-robust intervals.

Coverage shows the estimate and Wilson interval. Bias includes a normal-approximation 95% Monte Carlo interval across independent simulation replicates.

True propensity support is summarized over all simulated clusters in each design.

| Nuisance design | Estimator | True propensity p05–p95 | Extreme share | Successful | Coverage (Wilson 95%) | Bias (MC 95%) | RMSE | Mean interval width |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| both_nuisance_models_correct | unadjusted_clustered_aipw | 0.256–0.744 | 0.000 | 500/500 | 0.816 (408/500; 0.780–0.848) | 0.481 (0.441–0.521) | 0.663 | 1.826 |
| both_nuisance_models_correct | z_adjusted_clustered_aipw | 0.256–0.744 | 0.000 | 500/500 | 0.958 (479/500; 0.937–0.972) | -0.125 (-0.240–-0.010) | 1.316 | 2.931 |
| propensity_model_correct | unadjusted_clustered_aipw | 0.255–0.744 | 0.000 | 500/500 | 0.874 (437/500; 0.842–0.900) | 0.459 (0.417–0.500) | 0.657 | 1.898 |
| propensity_model_correct | z_adjusted_clustered_aipw | 0.255–0.744 | 0.000 | 500/500 | 0.968 (484/500; 0.949–0.980) | -0.011 (-0.147–0.126) | 1.552 | 3.175 |
| outcome_model_correct | unadjusted_clustered_aipw | 0.309–0.787 | 0.002 | 500/500 | 0.846 (423/500; 0.812–0.875) | 0.421 (0.382–0.460) | 0.609 | 1.830 |
| outcome_model_correct | z_adjusted_clustered_aipw | 0.309–0.787 | 0.002 | 500/500 | 0.964 (482/500; 0.944–0.977) | -0.078 (-0.213–0.057) | 1.543 | 2.919 |
| both_nuisance_models_misspecified | unadjusted_clustered_aipw | 0.308–0.791 | 0.002 | 500/500 | 0.808 (404/500; 0.771–0.840) | 0.527 (0.485–0.568) | 0.708 | 1.915 |
| both_nuisance_models_misspecified | z_adjusted_clustered_aipw | 0.308–0.791 | 0.002 | 500/500 | 0.966 (483/500; 0.946–0.979) | 0.289 (0.104–0.475) | 2.136 | 3.771 |

## Limits

- Synthetic data only; no real customer or experiment data are used.
- The observed covariate z is the only treatment confounder; cluster shocks are independent of treatment conditional on z.
- The study tests a parametric linear nuisance model and one omitted quadratic term, not flexible machine-learning nuisance models.
- AIPW intervals use CR1 with a t reference; this study does not test CR2 or wild-cluster-bootstrap inference.
- Coverage is conditional on successful estimates and describes these simulation designs only.
