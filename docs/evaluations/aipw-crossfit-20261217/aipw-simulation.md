# Cross-fitted AIPW doubly robust simulation

Protocol seed `20261217`, `100` replicates per case, and `2000` rows per replicate.

The cases check AIPW when one nuisance model is correct and the other is misspecified. Intervals use the estimator's normal approximation. Coverage is conditional on a successful estimate. Success rate includes every attempted replication. Usable coverage is the share of all attempts that produced an interval covering the truth. Wilson 95% intervals are reported for all three rates. Mean clipping is reported for AIPW.

| Case | Estimator | Conditional coverage | Coverage Wilson 95% | Success rate | Success Wilson 95% | Usable coverage | Usable coverage Wilson 95% | Bias | RMSE | Mean clipped share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `correct_outcome_misspecified_propensity` | `cross_fitted_aipw` | 0.960 (96/100) | 0.902–0.984 | 1.000 (100/100) | 0.963–1.000 | 0.960 (96/100) | 0.902–0.984 | -0.003 | 0.048 | 0.000 |
| `correct_outcome_misspecified_propensity` | `ipw` | 0.960 (96/100) | 0.902–0.984 | 1.000 (100/100) | 0.963–1.000 | 0.960 (96/100) | 0.902–0.984 | 0.065 | 0.083 | n/a |
| `correct_outcome_misspecified_propensity` | `regression_adjustment` | 0.950 (95/100) | 0.888–0.978 | 1.000 (100/100) | 0.963–1.000 | 0.950 (95/100) | 0.888–0.978 | -0.002 | 0.049 | n/a |
| `correct_propensity_misspecified_outcome` | `cross_fitted_aipw` | 0.950 (95/100) | 0.888–0.978 | 1.000 (100/100) | 0.963–1.000 | 0.950 (95/100) | 0.888–0.978 | 0.032 | 0.343 | 0.000 |
| `correct_propensity_misspecified_outcome` | `ipw` | 0.960 (96/100) | 0.902–0.984 | 1.000 (100/100) | 0.963–1.000 | 0.960 (96/100) | 0.902–0.984 | 0.021 | 0.271 | n/a |
| `correct_propensity_misspecified_outcome` | `regression_adjustment` | 0.890 (89/100) | 0.814–0.937 | 1.000 (100/100) | 0.963–1.000 | 0.890 (89/100) | 0.814–0.937 | 0.112 | 0.205 | n/a |

## Limits

- Synthetic iid rows only; no unmeasured confounding.
- Both nuisance models are parametric and use one measured covariate.
- Does not test poor overlap, clustered data, or LLM strategy selection.
