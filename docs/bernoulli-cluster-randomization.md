# Exact inference for Bernoulli cluster assignment

`bernoulli_cluster_randomization_test` tests a sharp constant-effect null when clusters are
assigned independently with known, possibly unequal, probabilities. It enumerates the complete
assignment space and uses the probability of each assignment in the randomization distribution.

## When to use it

Use this test only when the actual design assigned each cluster independently and the supplied
probabilities were fixed before outcomes were observed. The probability column must be constant
within each cluster. This procedure does not apply to fixed-count, blocked, matched-pair,
covariate-constrained, or observational assignments. Use `cluster_randomization_test` for supported
fixed-count and blocked designs.

The null is sharp: every cluster has the same additive treatment effect. The test does not test a
null that only the finite-population average effect is zero when effects vary between clusters.

## Statistic and p-value

Let cluster `j` have size `n_j`, known treatment probability `p_j`, observed treatment `Z_j`, and
observed cluster mean `Ybar_j`. For a candidate constant effect `tau`, impute the control potential
outcome as `Ybar_j(0) = Ybar_j - Z_j * tau`. For every possible assignment vector `z`, calculate

```text
T(z) = sum_j n_j * [z_j * (Ybar_j(0) + tau) / p_j
                    - (1 - z_j) * Ybar_j(0) / (1 - p_j)] / sum_j n_j
```

This is a size-weighted Horvitz-Thompson estimate, denoted `T_tau(z)`. It is defined for allocations
with no treated clusters or no control clusters. The test statistic is `T_tau(z) - tau`, because the
null says that the effect equals `tau`. The reported `statistic` is the observed null-centered value.
Under independent Bernoulli assignment, the allocation probability is

```text
Pr(Z = z) = product_j p_j ** z_j * (1 - p_j) ** (1 - z_j)
```

The reported p-value is the sum of these probabilities over allocations with a null-centered
statistic at least as extreme as the observed null-centered statistic. The two-sided option compares
absolute values. The one-sided options compare in the requested direction. Ties are included.
Computation uses log-probabilities before normalization to reduce underflow.

## Example

```python
from dsal.causal.randomization import bernoulli_cluster_randomization_test

result = bernoulli_cluster_randomization_test(
    data,
    treatment="assigned",
    outcome="conversion",
    cluster="store_id",
    assignment_probability="known_probability",
    null_effect=0.0,
    alternative="two-sided",
)
print(result.p_value)
```

The function requires a finite numeric outcome, binary treatment constant within clusters, and
known probabilities strictly between zero and one. It enumerates at most 250,000 assignments by
default. The cap can be lowered, but not raised above 250,000. No Monte Carlo approximation is
used. The result does not include a confidence interval.

## Verification

Tests compare the result with an independently enumerated unequal-probability example, verify
two-sided null centering where it changes the p-value, and check super-uniform p-values over every
assignment in a small design under a true sharp null. Tests also
cover all-treated and all-control observed assignments, invalid cluster-level inputs, and the
enumeration limit. These checks verify the implementation for the tested cases. They do not replace
validation for a study's actual assignment mechanism or establish power under all outcome models.
