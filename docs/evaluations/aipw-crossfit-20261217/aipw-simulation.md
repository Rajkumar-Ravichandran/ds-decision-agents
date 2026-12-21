# Cross-fitted AIPW doubly robust simulation

Protocol seed `20261217`, `100` replicates per case, and `2000` rows per replicate.

Two cases check AIPW when one nuisance model is correct and the other is misspecified. Two cases stress poor overlap with correctly specified nuisance models, one with a constant effect and one with a treatment effect that varies with x. Intervals use the estimator's normal approximation. Coverage is conditional on a successful estimate. Success rate includes every attempted replication. Usable coverage is the share of all attempts that produced an interval covering the truth. Wilson 95% intervals are reported for all three rates. Propensity, effective sample size, and weight diagnostics are reported where available.

| Case | Estimator | Conditional coverage | Coverage Wilson 95% | Success rate | Success Wilson 95% | Usable coverage | Usable coverage Wilson 95% | Bias | RMSE | Mean clipped share | Mean extreme share | Mean treated ESS | Mean control ESS | Mean max weight |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `correct_outcome_misspecified_propensity` | `cross_fitted_aipw` | 0.960 (96/100) | 0.902–0.984 | 1.000 (100/100) | 0.963–1.000 | 0.960 (96/100) | 0.902–0.984 | -0.003 | 0.048 | 0.000 | 0.000 | 1106.3 | 798.3 | 4.7 |
| `correct_outcome_misspecified_propensity` | `ipw` | 0.960 (96/100) | 0.902–0.984 | 1.000 (100/100) | 0.963–1.000 | 0.960 (96/100) | 0.902–0.984 | 0.065 | 0.083 | n/a | 0.000 | 1107.8 | 798.5 | 4.6 |
| `correct_outcome_misspecified_propensity` | `regression_adjustment` | 0.950 (95/100) | 0.888–0.978 | 1.000 (100/100) | 0.963–1.000 | 0.950 (95/100) | 0.888–0.978 | -0.002 | 0.049 | n/a | n/a | n/a | n/a | n/a |
| `correct_propensity_misspecified_outcome` | `cross_fitted_aipw` | 0.950 (95/100) | 0.888–0.978 | 1.000 (100/100) | 0.963–1.000 | 0.950 (95/100) | 0.888–0.978 | 0.032 | 0.343 | 0.000 | 0.000 | 777.8 | 974.1 | 10.4 |
| `correct_propensity_misspecified_outcome` | `ipw` | 0.960 (96/100) | 0.902–0.984 | 1.000 (100/100) | 0.963–1.000 | 0.960 (96/100) | 0.902–0.984 | 0.021 | 0.271 | n/a | 0.000 | 780.0 | 975.8 | 10.1 |
| `correct_propensity_misspecified_outcome` | `regression_adjustment` | 0.890 (89/100) | 0.814–0.937 | 1.000 (100/100) | 0.963–1.000 | 0.890 (89/100) | 0.814–0.937 | 0.112 | 0.205 | n/a | n/a | n/a | n/a | n/a |
| `poor_overlap_correct_nuisance_models` | `cross_fitted_aipw` | 0.970 (97/100) | 0.915–0.990 | 1.000 (100/100) | 0.963–1.000 | 0.970 (97/100) | 0.915–0.990 | 0.001 | 0.094 | 0.130 | 0.330 | 197.6 | 228.6 | 91.2 |
| `poor_overlap_correct_nuisance_models` | `ipw` | 0.710 (71/100) | 0.615–0.790 | 1.000 (100/100) | 0.963–1.000 | 0.710 (71/100) | 0.615–0.790 | 0.242 | 0.306 | n/a | 0.330 | 201.5 | 235.1 | 90.9 |
| `poor_overlap_correct_nuisance_models` | `regression_adjustment` | 0.940 (94/100) | 0.875–0.972 | 1.000 (100/100) | 0.963–1.000 | 0.940 (94/100) | 0.875–0.972 | 0.005 | 0.057 | n/a | n/a | n/a | n/a | n/a |
| `poor_overlap_heterogeneous_effect_correct_nuisance_models` | `cross_fitted_aipw` | 0.940 (94/100) | 0.875–0.972 | 1.000 (100/100) | 0.963–1.000 | 0.940 (94/100) | 0.875–0.972 | -0.010 | 0.112 | 0.127 | 0.327 | 196.9 | 232.9 | 90.4 |
| `poor_overlap_heterogeneous_effect_correct_nuisance_models` | `ipw` | 0.750 (75/100) | 0.657–0.825 | 1.000 (100/100) | 0.963–1.000 | 0.750 (75/100) | 0.657–0.825 | 0.380 | 0.464 | n/a | 0.326 | 203.4 | 238.1 | 89.5 |
| `poor_overlap_heterogeneous_effect_correct_nuisance_models` | `regression_adjustment` | 0.710 (71/100) | 0.615–0.790 | 1.000 (100/100) | 0.963–1.000 | 0.710 (71/100) | 0.615–0.790 | 0.106 | 0.126 | n/a | n/a | n/a | n/a | n/a |

## Limits

- Synthetic iid rows only; no unmeasured confounding.
- Both nuisance models are parametric and use one measured covariate.
- The poor-overlap case is a finite-sample stress test; it does not establish reliable inference when positivity fails.
- Does not test clustered data or LLM strategy selection.
