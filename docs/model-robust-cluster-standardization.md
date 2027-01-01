# Model-robust standardization for cluster trials

Use `cluster_standardized_mean_difference` when clusters receive randomized treatment and you want an adjusted marginal mean difference. The estimator uses a working outcome model for precision and a residual correction based on the known cluster assignment probabilities.

## Example

```python
from dsal.causal.cluster_standardization import cluster_standardized_mean_difference

result = cluster_standardized_mean_difference(
    data,
    treatment="assigned",
    outcome="conversion_rate",
    cluster="site_id",
    assignment_probability="treatment_probability",
    covariates=("baseline_rate", "site_size"),
    estimand="individual_average",
    cluster_weight="baseline_site_size",
)
```

The input is row level. Treatment and assignment probability must be constant within cluster. Outcomes and numeric baseline covariates are averaged within cluster before model fitting. The assignment probability must be known from the design; the function does not estimate it. `cluster_weight` names a positive, finite value repeated within each cluster. For an individual-average effect, use a weight that describes the target population before treatment assignment, such as the roster size at randomization.

## Estimands and calculation

For cluster `i`, let `A_i` be assignment, `p_i` its known treatment probability, `Ybar_i` its observed cluster mean, and `mhat_i(a)` the working model prediction under arm `a`. The corrected mean for arm `a` is

`mu_hat(a) = sum_i w_i * [mhat_i(a) + I(A_i=a) * (Ybar_i - mhat_i(a)) / p_i(a)] / sum_i w_i`,

where `p_i(1)=p_i` and `p_i(0)=1-p_i`. The reported effect is `mu_hat(1)-mu_hat(0)`.

- `cluster_average` sets each cluster weight to one.
- `individual_average` uses `cluster_weight` when supplied. Without it, the estimator uses the observed row count for backward compatibility and reports `cluster_weight_source="observed_row_count"`. A supplied column is reported as `column:<name>`.

The individual-average interpretation requires the weights to describe the same target population under both treatment assignments. The default observed row count is valid only when cluster size and represented participants are fixed before assignment. A fixed weight alone does not correct participant entry or exit, selective row inclusion, or missing outcomes. The function requires complete observed rows and does not determine whether their cluster means represent the target population.

The working model is cluster-mean OLS with an intercept, treatment indicator, and optional numeric baseline covariate means. The residual correction protects the point estimator from misspecification of this conditional mean model under the stated randomized assignment design. It does not protect against incorrect probabilities, post-treatment covariates, missing data, or violations of the assignment assumptions.

## Inference and limits

The function refits the working model after deleting each cluster. It uses the delete-one-cluster jackknife standard error and a two-sided Student t reference with `number of clusters - 1` degrees of freedom. This is an approximate interval and p-value. It is not an exact randomization procedure and can be unreliable with few clusters or extreme assignment probabilities.

If delete-one-cluster estimates are identical within a scale-based floating-point tolerance, the jackknife cannot estimate uncertainty. The function keeps the point estimate, sets the standard error, interval bounds, and p-value to `null`, and returns `inference_status="degenerate_jackknife"`. This status does not mean the effect is known without uncertainty or that the null is rejected.

The result also reports the minimum and maximum cluster sizes, their population coefficient of variation, and the minimum and maximum leave-one-cluster-out effect. It counts deletion estimates that reverse or remove the full-sample effect direction. A zero deletion estimate counts when the full-sample effect is nonzero. The count is zero when the full-sample estimate is exactly zero. These are descriptive sensitivity summaries from the same deletion fits used by the jackknife. They do not name clusters, apply a universal warning threshold, or replace design-based inference. Review the full trial design and the uncertainty interval with these values.

This is a limited sensitivity summary. It is not a full implementation of the [CARE protocol](https://doi.org/10.1002/sim.70610), which calls for broader cluster-influence diagnostics and side-by-side evaluation of design-based and model-based results.

The supported use case is independent Bernoulli assignment at the cluster level with known probabilities strictly between zero and one. A supplied `cluster_weight` must be a separate column, finite and positive, and constant within each cluster. The implementation rescales weights before averaging and rejects ranges that cannot be represented safely. It requires at least two treated and two control clusters, complete finite numeric outcomes and covariates, and a full-rank working model in every deletion. It does not implement blocked or fixed-count assignment, GLM, GEE, mixed models, outcome missingness, or repeated-treatment designs. It supports only additive covariate terms as supplied; callers can create baseline interaction columns before calling the function, but should justify the model and report those terms.

This implementation follows the model-robust standardization estimator described by Li et al. (2025). It is an independent implementation and is not a port of the R package. The original paper has a published correction for table labels; the authors report that the substantive results are unchanged.

## Reproducible stress study

Run:

```bash
uv run python experiments/evaluate_model_robust_cluster_standardization.py \
  --replicates 200 --clusters 40 --seed 20261231 \
  --json-out docs/evaluations/model-robust-cluster-standardization-20261231/results.json \
  --markdown-out docs/evaluations/model-robust-cluster-standardization-20261231/results.md
```

The seeded study compares the adjusted estimate with an unadjusted arm contrast. Cluster size depends on baseline, and the treatment effect depends on baseline and size. The fitted additive model omits both nonlinearity and treatment-effect interaction. It compares balanced Bernoulli assignment with a design that assigns known probabilities of 0.75 or 0.25 according to baseline sign. It reports bias and RMSE for every successful point estimate. Coverage, Wilson intervals, and mean interval width use only available intervals. Estimation failures and degenerate jackknife inference are counted separately. These are two profiles of one synthetic data-generating process. The results do not establish general superiority or validate all assignment mechanisms. The checked-in report is [results.md](evaluations/model-robust-cluster-standardization-20261231/results.md).

## References

- Li, F. et al. (2025), [Model-Robust Standardization in Cluster-Randomized Trials](https://doi.org/10.1002/sim.10258), *Statistics in Medicine*.
- [Published correction](https://doi.org/10.1002/sim.70447).
- [MRStdCRT package manual](https://cran.r-project.org/web/packages/MRStdCRT/MRStdCRT.pdf), for a separate reference implementation and documented estimands.
