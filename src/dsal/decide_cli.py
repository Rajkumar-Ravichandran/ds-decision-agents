"""The `decide` command: run and summarize the statistical decision agents."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console

from dsal.artifacts import atomic_write_text
from dsal.run_paths import validate_run_name, validate_seeds

load_dotenv()
app = typer.Typer(
    no_args_is_help=True,
    help="Statistical decision agents: experimentation, metric investigation, causal inference.",
)
console = Console()


def _seeds(text: str) -> list[int]:
    try:
        return validate_seeds(int(value) for value in text.split(","))
    except ValueError as exc:
        raise typer.BadParameter(
            "provide unique, non-negative integer seeds separated by commas",
            param_hint="--seeds",
        ) from exc


def _run_name(name: str) -> str:
    try:
        return validate_run_name(name)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--name") from exc


def _write_report_atomically(target: Path, contents: str) -> None:
    """Write a report through a temporary file in a pinned destination directory."""
    if target.name in {"", ".", ".."}:
        raise ValueError("output path must name a file")
    parent = target.parent.resolve(strict=True)
    use_dir_fd = os.open in os.supports_dir_fd and os.rename in os.supports_dir_fd
    parent_fd = None
    if use_dir_fd:
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        parent_fd = os.open(parent, directory_flags)
    temporary_name = f".{target.name}.{uuid.uuid4().hex}.tmp"
    temporary_path = parent / temporary_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = (
            os.open(temporary_name, flags, 0o600, dir_fd=parent_fd)
            if use_dir_fd
            else os.open(temporary_path, flags, 0o600)
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(contents)
        if use_dir_fd:
            os.replace(temporary_name, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        else:
            os.replace(temporary_path, parent / target.name)
    except BaseException:
        try:
            if use_dir_fd:
                os.unlink(temporary_name, dir_fd=parent_fd)
            else:
                temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


@app.command("practice-causal")
def practice_causal_cmd(
    rounds: int = typer.Option(5, min=1, max=40, help="Number of simulated cases."),
    scenario_seed: int = typer.Option(200_000, help="Seed for repeatable scenarios."),
    tier: str = typer.Option("standard", help="Scenario tier: standard or hard."),
    socratic: bool = typer.Option(
        False, "--socratic", help="Ask a grounded design question before each tool exercise."
    ),
) -> None:
    """Play causal cases with deterministic scoring and optional Socratic checks."""
    from dsal.causal.practice import PRACTICE_TIERS, practice_causal

    if tier not in PRACTICE_TIERS:
        raise typer.BadParameter(f"choose from {', '.join(PRACTICE_TIERS)}", param_hint="--tier")
    try:
        practice_causal(
            rounds=rounds,
            scenario_seed=scenario_seed,
            tier=tier,
            socratic=socratic,
            ask=input,
            say=lambda text: console.print(text, markup=False),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("memory-calibration")
def memory_calibration_cmd(
    input_path: str = typer.Option(..., "--input", help="JSONL belief-update predictions."),
    out: str = typer.Option("", help="Optional path for the JSON metrics report."),
    bins: int = typer.Option(10, min=2, max=100, help="Fixed confidence bins for ECE."),
    bootstrap_replicates: int = typer.Option(
        1000, min=100, max=10000, help="Case-cluster bootstrap replicates."
    ),
    seed: int = typer.Option(0, min=0, help="Seed for reproducible bootstrap intervals."),
) -> None:
    """Score confidence calibration and evidence-conditioned updates in agent memory."""
    from pathlib import Path

    from dsal.memory_eval import evaluate_memory_file

    try:
        result = evaluate_memory_file(
            input_path, bins=bins, bootstrap_replicates=bootstrap_replicates, seed=seed
        )
        rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if out:
            target = Path(out).expanduser()
            if target.is_symlink():
                raise ValueError("output path must not be a symlink")
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(target, rendered)
    except (OSError, UnicodeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if out:
        console.print(f"Memory calibration report written to {target}")
    else:
        console.print_json(rendered)


@app.command("abtest")
def abtest(
    name: str = typer.Option(
        ..., help="Run name (directory under the runs folder).", callback=_run_name
    ),
    model: str = typer.Option(
        None, help="LiteLLM model, or 'rules' for the decision-tree baseline"
    ),
    seeds: str = typer.Option("0"),
    n: int = typer.Option(45, help="Scenarios."),
    scenario_seed: int = typer.Option(0, help="Fixed simulator seed shared by both conditions."),
    workers: int = typer.Option(4),
    prompt_style: str = typer.Option(
        "guided", help="Workflow prompt: guided or unprescribed tool order."
    ),
) -> None:
    """Experimentation agent: preregister, analyze, decide; graded against known true effects."""
    from dsal.abtest.evaluate import run_abtest_eval
    from dsal.llm import default_model

    if prompt_style not in ("guided", "unprescribed"):
        raise typer.BadParameter("choose from guided, unprescribed", param_hint="--prompt-style")
    run_dir = run_abtest_eval(
        name,
        model or default_model(),
        _seeds(seeds),
        workers,
        n,
        scenario_seed=scenario_seed,
        prompt_style=prompt_style,
    )
    console.print_json(data=json.loads((run_dir / "summary.json").read_text()))


@app.command("abtest-sequential-binary")
def abtest_sequential_binary(
    control_successes: int = typer.Option(..., min=0),
    control_n: int = typer.Option(..., min=1),
    treatment_successes: int = typer.Option(..., min=0),
    treatment_n: int = typer.Option(..., min=1),
    look_number: int = typer.Option(..., min=1),
    planned_looks: int | None = typer.Option(None, min=1),
    alpha: float | None = typer.Option(None, min=0.000001, max=0.999999),
    schedule: str = typer.Option(
        "", help="Optional JSON file with the preregistered look schedule."
    ),
) -> None:
    """Monitor one binary outcome at a preregistered look in a finite look schedule."""
    from dsal.abtest.stats_tools import planned_look_bernoulli_difference

    try:
        schedule_hash = None
        if schedule:
            from dsal.abtest.look_schedule import load_binary_look_schedule

            planned = load_binary_look_schedule(Path(schedule).expanduser())
            if not 1 <= look_number <= planned["planned_looks"]:
                raise ValueError("look_number must identify a look in the supplied schedule")
            expected = planned["looks"][look_number - 1]
            if (control_n, treatment_n) != (expected["control_n"], expected["treatment_n"]):
                raise ValueError("arm sample sizes do not match the supplied schedule at this look")
            if planned_looks is not None and planned_looks != planned["planned_looks"]:
                raise ValueError("planned_looks does not match the supplied schedule")
            if alpha is not None and alpha != planned["alpha"]:
                raise ValueError("alpha does not match the supplied schedule")
            planned_looks = planned["planned_looks"]
            alpha = planned["alpha"]
            schedule_hash = planned["sha256"]
        elif planned_looks is None:
            raise ValueError("planned_looks is required when --schedule is not supplied")

        result = planned_look_bernoulli_difference(
            control_successes,
            control_n,
            treatment_successes,
            treatment_n,
            look_number,
            planned_looks,
            0.05 if alpha is None else alpha,
        )
        if schedule_hash is not None:
            result["schedule_sha256"] = schedule_hash
            result["schedule_validation"] = "arm sample sizes match the selected preregistered look"
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(data=result)


@app.command("abtest-plan")
def abtest_plan_cmd(
    input_path: str = typer.Option(..., "--input", help="JSON experiment portfolio plan."),
    out: str = typer.Option("", help="Optional path for the JSON schedule report."),
    time_limit_seconds: float | None = typer.Option(
        None, min=0.01, max=300, help="Optional solver time limit in seconds."
    ),
) -> None:
    """Schedule preregistered experiments under sample, staff, and concurrency limits."""
    from dsal.abtest.portfolio import plan_from_payload

    try:
        source = Path(input_path).expanduser()
        payload = json.loads(source.read_text(encoding="utf-8"))
        result = plan_from_payload(payload, time_limit_seconds=time_limit_seconds)
        rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if out:
            target = Path(out).expanduser()
            if target.is_symlink():
                raise ValueError("output path must not be a symlink")
            if target.resolve() == source.resolve() or (
                target.exists() and target.samefile(source)
            ):
                raise ValueError("output path must differ from the input path")
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_report_atomically(target, rendered)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if out:
        console.print(f"Experiment portfolio report written to {target}")
    else:
        console.print_json(rendered)


@app.command("abtest-cluster-plan")
def abtest_cluster_plan_cmd(
    baseline_mean: float = typer.Option(..., help="Expected control mean."),
    sd: float = typer.Option(..., help="Individual-level outcome standard deviation."),
    mde_relative: float = typer.Option(..., help="Smallest relative effect to detect."),
    cluster_size: int = typer.Option(
        ..., min=1, max=1_000_000, help="Equal completed participants per cluster."
    ),
    icc: float = typer.Option(..., min=0, max=1, help="Within-cluster intraclass correlation."),
    alpha: float = typer.Option(0.05, min=0.000001, max=0.999999),
    power: float = typer.Option(0.8, min=0.000001, max=0.999999),
    participant_retention: float = typer.Option(
        1.0,
        min=0.000001,
        max=1.0,
        help="Expected fraction of enrolled participants with an observed primary outcome.",
    ),
) -> None:
    """Plan a balanced, equal-size cluster-randomized experiment."""
    from dsal.abtest.stats_tools import required_clusters_per_arm

    try:
        result = required_clusters_per_arm(
            baseline_mean,
            sd,
            mde_relative,
            cluster_size,
            icc,
            alpha,
            power,
            participant_retention,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(data=result)


@app.command("abtest-cluster-sensitivity")
def abtest_cluster_sensitivity_cmd(
    baseline_mean: float = typer.Option(..., help="Expected control mean."),
    sd: float = typer.Option(..., help="Individual-level outcome standard deviation."),
    mde_relative: float = typer.Option(..., help="Smallest relative effect to detect."),
    cluster_sizes: str = typer.Option(
        ..., help="Comma-separated equal cluster sizes, with at most 10 values."
    ),
    iccs: str = typer.Option(..., help="Comma-separated plausible ICC values, with at most 10."),
    alpha: float = typer.Option(0.05, min=0.000001, max=0.999999),
    power: float = typer.Option(0.8, min=0.000001, max=0.999999),
) -> None:
    """Compare cluster-power plans across plausible sizes and ICC values."""
    from dsal.abtest.stats_tools import cluster_power_sensitivity

    size_tokens = cluster_sizes.split(",")
    icc_tokens = iccs.split(",")
    if any(not value.strip() for value in size_tokens):
        raise typer.BadParameter("cluster-sizes must be a comma-separated list of integers")
    if any(not value.strip() for value in icc_tokens):
        raise typer.BadParameter("iccs must be a comma-separated list of numbers")
    try:
        sizes = [int(value.strip()) for value in size_tokens]
        correlations = [float(value.strip()) for value in icc_tokens]
        result = cluster_power_sensitivity(
            baseline_mean, sd, mde_relative, sizes, correlations, alpha, power
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(data=result)


@app.command("causal")
def causal(
    name: str = typer.Option(
        ..., help="Run name (directory under the runs folder).", callback=_run_name
    ),
    model: str = typer.Option(
        None, help="LiteLLM model, or baseline:adjust_all / baseline:design_rules"
    ),
    seeds: str = typer.Option("0"),
    n: int = typer.Option(40, help="Scenarios."),
    workers: int = typer.Option(4),
    tier: str = typer.Option(
        "standard", help="Scenario tier: standard (original 8 families), hard, or all."
    ),
) -> None:
    """Causal agent: choose an identification strategy or abstain; graded against known SCMs."""
    from dsal.causal.evaluate import run_causal_eval
    from dsal.causal.simulator import TIERS
    from dsal.llm import default_model

    if tier not in TIERS:
        raise typer.BadParameter(f"choose from {', '.join(TIERS)}", param_hint="--tier")
    run_dir = run_causal_eval(name, model or default_model(), _seeds(seeds), workers, n, tier=tier)
    console.print_json(data=json.loads((run_dir / "summary.json").read_text()))


@app.command("rca")
def rca(
    name: str = typer.Option(
        ..., help="Run name (directory under the runs folder).", callback=_run_name
    ),
    model: str = typer.Option(None, help="LiteLLM model; ignored with --baseline"),
    baseline: bool = typer.Option(
        False, help="Deterministic significance + top-contributor baseline"
    ),
    multi: bool = typer.Option(
        False, help="With --baseline: flag every slice that stands out within its dimension"
    ),
    critic: bool = typer.Option(True, help="Score the critic-checked report as primary"),
    seeds: str = typer.Option("0"),
    n: int = typer.Option(40, help="Scenarios."),
    workers: int = typer.Option(4),
) -> None:
    """Metric investigation agent: is the change real, expected, or a data issue, and why."""
    from dsal.llm import default_model
    from dsal.rca.evaluate import run_rca_eval

    run_dir = run_rca_eval(
        name,
        model or default_model(),
        _seeds(seeds),
        workers,
        n,
        mode=("baseline_multi" if multi else "baseline") if baseline else "agent",
        critic=critic,
    )
    console.print_json(data=json.loads((run_dir / "summary.json").read_text()))


@app.command("report")
def report_cmd(
    runs: list[str] = typer.Argument(None, help="Run names; default: every decision-agent run."),
    out: str = typer.Option("", help="Also write the markdown here."),
) -> None:
    """Markdown tables of decision-agent runs."""
    from pathlib import Path

    from dsal.paths import RUNS_DIR
    from dsal.report import report

    names = runs or sorted(p.name for p in RUNS_DIR.glob("*") if (p / "summary.json").exists())
    try:
        text = report(names)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc), param_hint="RUN") from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="RUN") from exc
    if out:
        Path(out).write_text(text)
    console.print(text)


@app.command("seal-run")
def seal_run_cmd(run_dir: Path = typer.Option(..., help="Completed run directory.")) -> None:
    """Write a local integrity manifest for a completed evaluation run."""
    from dsal.run_integrity import seal_run

    try:
        result = seal_run(run_dir)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--run-dir") from exc
    console.print_json(data=result)


@app.command("verify-run")
def verify_run_cmd(run_dir: Path = typer.Option(..., help="Sealed run directory.")) -> None:
    """Check standard run artifacts against their local integrity manifest."""
    from dsal.run_integrity import verify_run

    try:
        result = verify_run(run_dir)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--run-dir") from exc
    console.print_json(data=result)
    if result["status"] != "pass":
        raise typer.Exit(code=1)


@app.command("mlflow-log")
def mlflow_log_cmd(
    runs: list[str] = typer.Argument(..., help="Completed run names to import."),
    experiment: str = typer.Option("ds-decision-agents", help="MLflow experiment name."),
    tracking_uri: str = typer.Option(
        "", help="Tracking store URI. The default is a local SQLite database."
    ),
    allow_remote: bool = typer.Option(
        False, help="Allow a non-local tracking URI. This sends selected metadata to that service."
    ),
) -> None:
    """Import completed run summaries into a local or explicitly approved MLflow store."""
    from dsal.mlflow_export import log_runs_to_mlflow

    try:
        results = log_runs_to_mlflow(
            runs,
            experiment_name=experiment,
            tracking_uri=tracking_uri or None,
            allow_remote=allow_remote,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(data=results)


@app.command("workflow-scorecard")
def workflow_scorecard_cmd(
    run_dirs: list[Path] = typer.Argument(..., help="Saved A/B, RCA, or causal run directories."),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write the JSON scorecard."),
    markdown_out: Path | None = typer.Option(
        None, "--markdown-out", help="Write a concise Markdown scorecard."
    ),
) -> None:
    """Score workflow completion separately from deterministic decision quality."""
    from dsal.workflow_scorecard import evaluate_workflow_scorecard, write_workflow_scorecard

    try:
        report = evaluate_workflow_scorecard(run_dirs)
        if json_out is not None or markdown_out is not None:
            write_workflow_scorecard(report, json_out, markdown_out, input_dirs=run_dirs)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="RUN_DIR") from exc
    console.print_json(data=report)


@app.command("workflow-compare")
def workflow_compare_cmd(
    baseline_run: Path = typer.Argument(..., help="Complete baseline run directory."),
    candidate_run: Path = typer.Argument(..., help="Complete candidate run directory."),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write the JSON comparison."),
    markdown_out: Path | None = typer.Option(
        None, "--markdown-out", help="Write a concise Markdown comparison."
    ),
    bootstrap_replicates: int = typer.Option(5000, "--bootstrap-replicates", min=100, max=20_000),
    bootstrap_seed: int = typer.Option(0, "--bootstrap-seed", min=0),
) -> None:
    """Compare matched complete runs with paired task-cluster uncertainty intervals."""
    from dsal.workflow_scorecard import compare_workflow_runs, write_workflow_comparison

    try:
        report = compare_workflow_runs(
            baseline_run,
            candidate_run,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed,
        )
        if json_out is not None or markdown_out is not None:
            write_workflow_comparison(report, json_out, markdown_out, [baseline_run, candidate_run])
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="RUN_DIR") from exc
    console.print_json(data=report)


if __name__ == "__main__":
    app()
