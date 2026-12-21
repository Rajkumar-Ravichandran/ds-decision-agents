# Sensitivity to unmeasured confounding in linear OLS

The hard causal tier includes `ovb_sensitivity`, a deterministic implementation of the partial-
R² omitted-variable sensitivity method from [Cinelli and Hazlett (2020)](https://doi.org/10.1111/rssb.12348).
It answers a narrow question: how strong would omitted variables need to be, conditional on the
included covariates, to move a linear OLS coefficient or its confidence interval to a chosen
threshold?

## Use

After selecting a defensible pre-treatment adjustment set, call the tool with that same set:

```text
ovb_sensitivity(covariates=["prior_spend", "tenure_months"])
```

The result reports:

- The coefficient and interval from a classical OLS fit.
- The treatment-outcome partial R².
- The equal-strength robustness value that can reduce the coefficient to zero.
- The equal-strength robustness value that can make the confidence interval include zero.
- Per-covariate partial R² benchmarks for treatment and outcome.

For a stated hypothetical confounder, pass both `r2_treatment` and `r2_outcome`. The result then
shows the worst-direction bias, adjusted coefficient, standard error, and interval. Each value must
be between zero (inclusive) and one (exclusive).

## Interpretation

A robustness value is a threshold, not evidence that such a confounder exists. The benchmark values
measure conditional association. They do not show that an observed covariate is a confounder. A
large robustness value does not establish causal identification. If the study description says an
unrecorded common cause drives treatment and outcome, the agent must abstain.

The formula uses classical OLS standard errors. It does not apply to the HC1 interval from
`regression_adjustment`, clustered standard errors, IPW, AIPW, IV, or DiD. The tool is available only
in the hard tier so the standard-tier prompt and tool contract remain unchanged.

## Verification

The estimator test constructs a known omitted confounder. It calculates the confounder's two
partial R² values from nested regressions, then checks that the sensitivity-adjusted coefficient,
standard error, and interval match the regression that includes that confounder. Other tests cover
the robustness-value identity, invalid sensitivity values, and hard-tier tool exposure.
