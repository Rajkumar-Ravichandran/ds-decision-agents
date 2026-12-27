# Power-aware experiment portfolio planning

The A/B agent reviews one experiment at a time. The portfolio planner adds an offline scheduling
step for teams that have more proposals than weekly engineering time, traffic, or experiment slots.

```bash
uv run decide abtest-plan --input examples/experiment-portfolio.json
```

The planner uses the existing two-arm, two-sided sample-size calculation. It treats each design as
1:1 allocation and computes the required participant count as twice the required sample per arm.
It then schedules each registered proposal at most once within the requested number of weeks.

## Planning model

Each proposal has a predeclared baseline mean, standard deviation, relative minimum detectable
effect, alpha, and target power. The sample-size calculation produces a per-arm sample requirement.
The audience capacity in the input file estimates how many eligible participants can enter a test
each week. The estimated runtime is the ceiling of required total participants divided by that
weekly capacity.

The optimizer applies these rules:

- Unregistered proposals are excluded.
- Proposals for the same audience cannot overlap.
- A proposal uses engineering days in its start week.
- The planner enforces the engineering-day and concurrent-test limits in every week.
- Proposals with the same optional `conflict_groups` key cannot overlap, even when their audience
  labels differ. Proposals with the same audience cannot overlap by default.
- The objective maximizes the sum of supplied priority points. If priority totals tie, it prefers
  an earlier total start week.

Priority points express the requester's planning preference. They are not expected treatment
effects, probabilities of success, or causal estimates. The solver uses SciPy's mixed-integer
linear-programming interface and HiGHS. The project already depends on SciPy, so the feature does
not add a second optimization package.

Week indexes in the JSON output start at zero. The `finish_week` value is inclusive. A `feasible`
status means the solver found a valid schedule before its time limit but did not prove it optimal.
Use `optimality_gap` to inspect the reported gap when one is available. A `no_solution` status means
the solver returned no schedule before its time limit. It does not mean the planning input is
mathematically infeasible.

## Input fields

The example file shows the full format. Every experiment needs an ID, audience, positive integer
priority score, baseline mean, standard deviation, relative MDE, and non-negative engineering days.
Alpha, target power, `preregistered`, and `conflict_groups` have defaults of 0.05, 0.8, `true`, and
an empty list. Use conflict groups when distinct audience labels can still share users or interfere.

The planner expects positive integer weekly audience capacities, a non-negative integer weekly
engineering limit, a positive integer concurrency limit, and a horizon from 1 through 52 weeks.
The optional solver time limit must be greater than 0 and no more than 300 seconds.

## Limits

This is a planning aid. It does not forecast actual traffic, account for traffic variation across
weeks, allow changing capacity during the horizon, model dependencies between experiments, allocate
unequal treatment ratios, or estimate implementation effort. Same-audience experiments are treated
as mutually exclusive for their full runtimes. The planner does not infer audience overlap. Add a
shared conflict group when different audience labels can still share users. The planner does not
correct family-wise error or other multiple-testing risk across selected experiments. Review the
assumptions and adjust the input before using a schedule. Confirm actual power and experiment
validity with the existing A/B analysis tools after data collection.

The included example is synthetic. It is a demonstration of the planner and not a measured business
result.
