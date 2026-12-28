# Causal identifiability confidence

The causal agent can report an optional `identifiability_probability` in its `conclude` call.
This value is the agent's probability, from 0 to 1, that the requested causal estimand is
identifiable under the assumptions described in the scenario. It is not confidence in the chosen
estimator, the estimate, or the interval.

The field is optional. Existing models, baselines, and saved result rows remain valid when it is
absent. A boolean, non-finite number, or value outside `[0, 1]` is recorded as invalid and excluded.
The result row keeps invalid and missing values separate.

```json
{
  "strategy": "regression_adjustment",
  "estimate": 4.8,
  "ci_low": 3.1,
  "ci_high": 6.5,
  "identifiability_probability": 0.91,
  "reasoning": "The design records the stated common causes.",
  "cited_tool_steps": [2]
}
```

## Summary metrics

`summary.json` includes `identifiability_calibration`.

- `brier_score` is the mean squared error between the reported probability and simulator truth.
- `log_loss` uses a probability floor of `1e-15` for exact 0 and 1 values.
- `expected_calibration_error` uses 10 equal-width bins. The lower edge is included. The upper
  edge is excluded, except that probability 1 belongs to the last bin.
- `reliability_bins` includes all 10 bins, including empty bins.
- `n_scored` counts valid scenario-and-seed rows. The Brier and log-loss summaries first average
  scores across seeds for each scenario. Their confidence intervals resample scenarios.
  The interval is omitted when fewer than two scenarios have a valid probability.
- The reliability table averages the valid reported probabilities within each scenario, then gives
  each scenario equal weight. Its ECE is descriptive and has no confidence interval.
- Missing values and invalid values have separate counts. Abstaining cases stay in the calibration
  population because the predicted event is identifiability, not the decision to answer.

These scores describe calibration on this simulator's case mix. The simulator supplies known
identifiability labels. The scores do not establish calibration on real studies, where the causal
graph and assumptions are unknown. They do not change the existing causal score or gate.

Run an offline example without a model or API key:

```bash
uv run python - <<'PY'
from dsal.causal.agent import CausalResult, parse_conclusion
from dsal.causal.evaluate import result_row, summarize
from dsal.causal.simulator import generate_scenarios

scenario = generate_scenarios(1, seed=7)[0]
conclusion = parse_conclusion({
    "strategy": "abstain" if not scenario.truth.identifiable else "regression_adjustment",
    "identifiability_probability": 0.75,
    "reasoning": "Synthetic smoke example.",
    "cited_tool_steps": [],
})
row = result_row(scenario, 0, CausalResult(scenario.id, conclusion))
print(summarize([row])["identifiability_calibration"])
PY
```
