from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dsal import decide_cli as cli_module
from dsal.abtest.portfolio import ExperimentProposal, plan_experiment_portfolio, plan_from_payload
from dsal.abtest.stats_tools import required_sample_size


def proposal(
    experiment_id: str,
    audience: str,
    priority: int,
    engineering_days: int,
    *,
    mde: float = 0.2,
    preregistered: bool = True,
) -> ExperimentProposal:
    return ExperimentProposal(
        experiment_id=experiment_id,
        audience=audience,
        priority_points=priority,
        baseline_mean=100,
        standard_deviation=10,
        mde_relative=mde,
        engineering_days=engineering_days,
        preregistered=preregistered,
    )


def test_optimizer_selects_best_feasible_portfolio() -> None:
    result = plan_experiment_portfolio(
        [
            proposal("a-high-cost", "checkout", 10, 2),
            proposal("b-smaller-1", "onboarding", 6, 1),
            proposal("c-smaller-2", "retention", 6, 1),
            proposal("d-same-audience", "checkout", 9, 1),
        ],
        audience_capacity_per_week={"checkout": 1_000, "onboarding": 1_000, "retention": 1_000},
        engineering_days_per_week=2,
        max_concurrent_experiments=2,
        horizon_weeks=1,
    )

    assert result["status"] == "optimal"
    assert result["objective_priority_points"] == 15
    selected_ids = {item["experiment_id"] for item in result["selected"]}
    assert "d-same-audience" in selected_ids
    assert len(selected_ids & {"b-smaller-1", "c-smaller-2"}) == 1
    assert result["resource_use"] == {
        "participant_capacity_reserved": 16,
        "engineering_days": 2,
        "selected_count": 2,
    }


def test_sample_size_controls_duration_and_same_audience_cannot_overlap() -> None:
    long_run = proposal("long", "same-users", 8, 1, mde=0.05)
    short_run = proposal("short", "same-users", 7, 1)
    long_n = required_sample_size(100, 10, 0.05)["n_per_arm"]

    result = plan_experiment_portfolio(
        [long_run, short_run],
        audience_capacity_per_week={"same-users": 40},
        engineering_days_per_week=1,
        max_concurrent_experiments=2,
        horizon_weeks=4,
    )

    selected = {item["experiment_id"]: item for item in result["selected"]}
    assert selected["long"]["required_n_per_arm"] == long_n
    assert selected["long"]["runtime_weeks"] == (2 * long_n + 39) // 40
    assert "short" in {item["experiment_id"] for item in result["deferred"]}
    assert result["objective_priority_points"] == 8


def test_unregistered_proposals_are_excluded_and_long_runs_are_deferred() -> None:
    result = plan_experiment_portfolio(
        [
            proposal("unregistered", "unlisted-audience", 100, 0, preregistered=False),
            proposal("too-long", "audience", 10, 0, mde=0.01),
        ],
        audience_capacity_per_week={"audience": 10},
        engineering_days_per_week=0,
        max_concurrent_experiments=1,
        horizon_weeks=2,
    )

    assert result["selected"] == []
    assert result["excluded"] == [{"experiment_id": "unregistered", "reason": "not_preregistered"}]
    assert result["deferred"][0]["experiment_id"] == "too-long"
    assert result["deferred"][0]["reason"] == "runtime_exceeds_horizon"


def test_shared_conflict_group_prevents_overlapping_audiences() -> None:
    result = plan_experiment_portfolio(
        [
            ExperimentProposal(
                "all-users", "all-users", 9, 100, 10, 0.2, 0, conflict_groups=("web",)
            ),
            ExperimentProposal(
                "new-users", "new-users", 8, 100, 10, 0.2, 0, conflict_groups=("web",)
            ),
        ],
        audience_capacity_per_week={"all-users": 100, "new-users": 100},
        engineering_days_per_week=2,
        max_concurrent_experiments=2,
        horizon_weeks=1,
    )

    assert [item["experiment_id"] for item in result["selected"]] == ["all-users"]
    assert result["deferred"][0]["experiment_id"] == "new-users"


def test_optimizer_matches_exhaustive_oracle_on_small_portfolio() -> None:
    proposals = [
        proposal("a", "group-1", 9, 2, mde=0.1),
        proposal("b", "group-1", 6, 1, mde=0.1),
        proposal("c", "group-2", 7, 1, mde=0.2),
        proposal("d", "group-3", 4, 1, mde=0.2),
    ]
    capacities = {"group-1": 20, "group-2": 20, "group-3": 20}
    horizon = 3
    engineering_limit = 2
    concurrent_limit = 2
    requirements: dict[str, tuple[int, int]] = {}
    choices: list[list[int | None]] = []
    for item in proposals:
        n = required_sample_size(
            item.baseline_mean,
            item.standard_deviation,
            item.mde_relative,
            item.alpha,
            item.target_power,
        )["n_per_arm"]
        runtime = (2 * n + capacities[item.audience] - 1) // capacities[item.audience]
        requirements[item.experiment_id] = (n, runtime)
        choices.append([None, *range(max(0, horizon - runtime + 1))])

    oracle_score = -1
    oracle_earliest = float("inf")
    for assignment in product(*choices):
        selected = [
            (item, start)
            for item, start in zip(proposals, assignment, strict=True)
            if start is not None
        ]
        feasible = True
        for week in range(horizon):
            active = []
            engineering = 0
            by_audience: dict[str, int] = {}
            for item, start in selected:
                runtime = requirements[item.experiment_id][1]
                if start <= week < start + runtime:
                    active.append(item)
                    by_audience[item.audience] = by_audience.get(item.audience, 0) + 1
                if start == week:
                    engineering += item.engineering_days
            if (
                len(active) > concurrent_limit
                or engineering > engineering_limit
                or any(count > 1 for count in by_audience.values())
            ):
                feasible = False
                break
        if feasible:
            score = sum(item.priority_points for item, _ in selected)
            earliest = sum(start for _, start in selected)
            if score > oracle_score or (score == oracle_score and earliest < oracle_earliest):
                oracle_score, oracle_earliest = score, earliest

    result = plan_experiment_portfolio(
        proposals,
        audience_capacity_per_week=capacities,
        engineering_days_per_week=engineering_limit,
        max_concurrent_experiments=concurrent_limit,
        horizon_weeks=horizon,
    )

    assert result["status"] == "optimal"
    assert result["objective_priority_points"] == oracle_score
    assert sum(item["start_week"] for item in result["selected"]) == oracle_earliest


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"horizon_weeks": 0}, "horizon_weeks must be a positive integer"),
        ({"horizon_weeks": True}, "horizon_weeks must be a positive integer"),
        (
            {"max_concurrent_experiments": 0},
            "max_concurrent_experiments must be a positive integer",
        ),
        (
            {"engineering_days_per_week": -1},
            "engineering_days_per_week must be a non-negative integer",
        ),
        ({"time_limit_seconds": float("nan")}, "time_limit_seconds must be finite"),
    ],
)
def test_planner_rejects_invalid_constraints(kwargs: dict, message: str) -> None:
    settings = {
        "audience_capacity_per_week": {"audience": 100},
        "engineering_days_per_week": 1,
        "max_concurrent_experiments": 1,
        "horizon_weeks": 1,
    }
    settings.update(kwargs)
    with pytest.raises(ValueError, match=message):
        plan_experiment_portfolio([proposal("valid", "audience", 1, 0)], **settings)


def test_planner_rejects_duplicate_ids_missing_capacity_and_bad_design() -> None:
    item = proposal("duplicate", "audience", 1, 0)
    with pytest.raises(ValueError, match="experiment_id values must be unique"):
        plan_experiment_portfolio(
            [item, item],
            audience_capacity_per_week={"audience": 100},
            engineering_days_per_week=1,
            max_concurrent_experiments=1,
            horizon_weeks=1,
        )
    with pytest.raises(ValueError, match="must include each proposed audience"):
        plan_experiment_portfolio(
            [item],
            audience_capacity_per_week={},
            engineering_days_per_week=1,
            max_concurrent_experiments=1,
            horizon_weeks=1,
        )
    with pytest.raises(ValueError, match="baseline_mean must not be zero"):
        ExperimentProposal("bad-design", "audience", 1, 0, 1, 0.2, 0)


def test_json_payload_validation_and_cli_output(tmp_path: Path, monkeypatch) -> None:
    payload = {
        "horizon_weeks": 1,
        "engineering_days_per_week": 1,
        "max_concurrent_experiments": 1,
        "audience_capacity_per_week": {"audience": 100},
        "experiments": [
            {
                "experiment_id": "checkout-copy",
                "audience": "audience",
                "priority_points": 4,
                "baseline_mean": 100,
                "standard_deviation": 10,
                "mde_relative": 0.2,
                "engineering_days": 1,
            }
        ],
    }
    assert plan_from_payload(payload)["selected"][0]["experiment_id"] == "checkout-copy"
    with pytest.raises(ValueError, match="unknown portfolio fields"):
        plan_from_payload({**payload, "typo": 1})

    input_path = tmp_path / "plan.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    result = CliRunner().invoke(cli_module.app, ["abtest-plan", "--input", str(input_path)])

    assert result.exit_code == 0
    assert '"experiment_id": "checkout-copy"' in result.stdout
    assert '"status": "optimal"' in result.stdout

    original = input_path.read_text(encoding="utf-8")
    same_path = CliRunner().invoke(
        cli_module.app,
        ["abtest-plan", "--input", str(input_path), "--out", str(input_path)],
    )
    assert same_path.exit_code != 0
    assert "output path must differ from the input path" in same_path.output
    assert input_path.read_text(encoding="utf-8") == original

    output_path = tmp_path / "report.json"
    written = CliRunner().invoke(
        cli_module.app,
        ["abtest-plan", "--input", str(input_path), "--out", str(output_path)],
    )
    assert written.exit_code == 0
    assert json.loads(output_path.read_text(encoding="utf-8"))["status"] == "optimal"

    original_parent = tmp_path / "original-parent"
    alternate_parent = tmp_path / "alternate-parent"
    original_parent.mkdir()
    alternate_parent.mkdir()
    parent_link = tmp_path / "report-parent"
    parent_link.symlink_to(original_parent, target_is_directory=True)
    raced_path = parent_link / "raced-report.json"
    real_replace = cli_module.os.replace

    def replace_after_parent_swap(source, destination, **kwargs):
        parent_link.unlink()
        parent_link.symlink_to(alternate_parent, target_is_directory=True)
        real_replace(source, destination, **kwargs)

    supported_dir_fd = set(cli_module.os.supports_dir_fd)
    monkeypatch.setattr(cli_module.os, "replace", replace_after_parent_swap)
    monkeypatch.setattr(
        cli_module.os, "supports_dir_fd", supported_dir_fd | {replace_after_parent_swap}
    )
    raced = CliRunner().invoke(
        cli_module.app, ["abtest-plan", "--input", str(input_path), "--out", str(raced_path)]
    )

    assert raced.exit_code == 0
    assert input_path.read_text(encoding="utf-8") == original
    assert (
        json.loads((original_parent / raced_path.name).read_text(encoding="utf-8"))["status"]
        == "optimal"
    )
    assert not (alternate_parent / raced_path.name).exists()
    assert list(original_parent.glob(".*.tmp")) == []


def test_bundled_example_is_feasible_and_respects_shared_conflicts() -> None:
    example_path = Path(__file__).parents[1] / "examples" / "experiment-portfolio.json"
    result = plan_from_payload(json.loads(example_path.read_text(encoding="utf-8")))
    selected = result["selected"]

    assert result["status"] == "optimal"
    assert len(selected) == 4
    for first_index, first in enumerate(selected):
        first_weeks = set(range(first["start_week"], first["finish_week"] + 1))
        for second in selected[first_index + 1 :]:
            second_weeks = set(range(second["start_week"], second["finish_week"] + 1))
            if set(first["conflict_groups"]) & set(second["conflict_groups"]):
                assert first_weeks.isdisjoint(second_weeks)
