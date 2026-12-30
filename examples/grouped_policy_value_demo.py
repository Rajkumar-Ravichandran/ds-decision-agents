"""Run a reproducible grouped policy-value example using synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dsal.causal.estimators import cross_fitted_policy_value_by_group


def make_evaluation_data(seed: int = 20261230, n: int = 5000) -> pd.DataFrame:
    """Create an independent-row example with known treatment effects by region."""
    rng = np.random.default_rng(seed)
    region = np.where(np.arange(n) % 2 == 0, "north", "south")
    prior_value = rng.normal(size=n)
    propensity = 1 / (1 + np.exp(-(-0.2 + 0.7 * prior_value)))
    assigned_treatment = rng.binomial(1, propensity)
    frozen_rule = (prior_value > 0).astype(int)
    treatment_effect = np.where(region == "north", 2.0, 5.0)
    retained_revenue = (
        100.0
        + 0.8 * prior_value
        + assigned_treatment * treatment_effect
        + rng.normal(scale=1.0, size=n)
    )
    return pd.DataFrame(
        {
            "assigned_treatment": assigned_treatment,
            "retained_revenue": retained_revenue,
            "prior_value": prior_value,
            "frozen_rule": frozen_rule,
            "region": region,
        }
    )


def main() -> None:
    data = make_evaluation_data()
    result = cross_fitted_policy_value_by_group(
        data,
        treatment="assigned_treatment",
        outcome="retained_revenue",
        covariates=["prior_value"],
        policy="frozen_rule",
        group_column="region",
        folds=5,
        seed=20261230,
    )
    print(json.dumps(result.to_dict(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
