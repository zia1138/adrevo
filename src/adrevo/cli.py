"""Load the project's Python configuration and run Harbor evolution on Ray."""

import math
import os
import runpy
import signal
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import questionary
import ray
import typer
import yaml

import docker
from docker.errors import DockerException
from loguru import logger

from adrevo import harbor
from adrevo.config import AdrevoConfig, Transition
from adrevo.search import search

app = typer.Typer()


@app.callback()
def main() -> None:
    """Evolve Harbor tasks with Ray."""

def docker_is_available() -> bool:
    client = None
    try:
        client = docker.from_env(timeout=5)
        return client.ping()
    except DockerException:
        return False
    finally:
        if client is not None:
            client.close()

def resolve_paths(config: AdrevoConfig, root: Path) -> AdrevoConfig:
    """Resolve task, archive and job paths relative to the supplied project root."""
    def absolute(path: Path) -> Path:
        return (root / path).resolve()

    tiers = []
    for tier in config.tiers:
        assignments = tuple(
            replace(a, job_yaml_path=absolute(a.job_yaml_path))
            for a in tier.assignments
        )
        tiers.append(replace(tier, assignments=assignments))
    return replace(
        config,
        task=absolute(config.task),
        archive=absolute(config.archive),
        tiers=tuple(tiers),
        distiller_job_yaml_path=absolute(config.distiller_job_yaml_path),
        planner_job_yaml_path=absolute(config.planner_job_yaml_path),
    )


def validate_search(config: AdrevoConfig) -> None:
    """Catch configuration mistakes before dispatching paid Harbor jobs."""
    if not config.tiers:
        raise ValueError("Choose at least one tier")
    if type(config.max_races) is not int or config.max_races < 0:
        raise ValueError("max_races must be a nonnegative integer")
    if type(config.planner_attempts) is not int or config.planner_attempts < 1:
        raise ValueError("planner_attempts must be a positive integer")
    if type(config.distiller_attempts) is not int or config.distiller_attempts < 1:
        raise ValueError("distiller_attempts must be a positive integer")
    if type(config.optimizer_attempts) is not int or config.optimizer_attempts < 1:
        raise ValueError("optimizer_attempts must be a positive integer")
    harbor.validate_task(config.task)
    for folder in ("environment", "tests", "solution"):
        if config.archive.is_relative_to(config.task / folder):
            raise ValueError(f"The archive must be outside the task's {folder} directory")

    names = {tier.name for tier in config.tiers}
    if len(names) != len(config.tiers):
        raise ValueError("Tier names must be unique")
    if config.start_tier not in names:
        raise ValueError(f"Unknown start tier: {config.start_tier}")

    # A project can use the same job for all three roles.
    job_paths = {config.planner_job_yaml_path, config.distiller_job_yaml_path}
    for tier in config.tiers:
        if not tier.name or Path(tier.name).name != tier.name or not tier.assignments:
            raise ValueError("Each tier needs a simple name and at least one assignment")
        if not tier.on_stagnation:
            raise ValueError(f"{tier.name} needs at least one stagnation transition")
        for action in (tier.on_progress, *tier.on_stagnation):
            if not isinstance(action, Transition) or action.tier not in names:
                raise ValueError(f"Invalid transition from {tier.name}: {action!r}")
            if action.distill not in ("none", "race", "history"):
                raise ValueError(f"{tier.name} requires distill to be 'none', 'race' or 'history'")
            if type(action.restart) is not bool:
                raise ValueError(f"{tier.name} needs a boolean restart flag")
        if tier.stop_policy not in ("first_win", "grace", "finish"):
            raise ValueError(f"Unknown stop policy for {tier.name}")
        limits = (tier.race_seconds, tier.grace_seconds)
        if any(not math.isfinite(v) or v < 0 for v in limits) or not tier.race_seconds:
            raise ValueError(f"Invalid deadline or grace period for {tier.name}")
        if any(type(a.copies) is not int or a.copies < 1 for a in tier.assignments):
            raise ValueError(f"{tier.name} needs positive integer copy counts")
        job_paths.update(a.job_yaml_path for a in tier.assignments)

    for job_yaml_path in job_paths:
        harbor.validate_job(job_yaml_path)


def _load_project_config(
    task_dir: Path, config: Path | None, non_interactive: bool
) -> AdrevoConfig:
    """Resolve a project's Python configuration and load its settings once.

    An explicit path wins. Otherwise discover config.py and config_*.py in
    the task directory. A single match is automatic, and multiple matches
    require a selection. The project defines tiers and the initial task.
    """
    if config is None:
        candidates = [task_dir / "config.py", *sorted(task_dir.glob("config_*.py"))]
        choices = [path.name for path in candidates if path.is_file()]
        if not choices:
            raise typer.BadParameter("Provide a project config.py or select --config.")
        if len(choices) == 1:
            config = Path(choices[0])
        else:
            if non_interactive:
                raise typer.BadParameter("Multiple configs found. Select one with --config.")
            selected = questionary.select("Select a configuration", choices=choices).ask()
            if selected is None:
                raise typer.Abort()
            config = Path(selected)

    path = (task_dir / config).resolve()
    if not path.is_file():
        raise typer.BadParameter(f"Config file not found: {path}")
    try:
        get_config = runpy.run_path(str(path)).get("get_adrevo_config")
        if not callable(get_config):
            raise ValueError("Define get_adrevo_config() in the config file.")
        settings = get_config()
        if not isinstance(settings, AdrevoConfig):
            raise TypeError("get_adrevo_config() must return an AdrevoConfig")
        return resolve_paths(settings, task_dir)
    except Exception as exc:
        raise typer.BadParameter(f"Invalid configuration in {path}: {exc}") from exc


@contextmanager
def _ray_session(address: str | None, debug: bool):
    """Keep Ray connected through cancellation, teardown and archival."""
    env_vars = {}
    if debug:
        env_vars.update({"RAY_DEBUG": "1", "RAY_DEBUG_POST_MORTEM": "1"})
    # Inject ADREVO_DEBUG_DIR into the Ray environment to allow saving of temporary harbor tasks.
    if debug_dir := os.environ.get("ADREVO_DEBUG_DIR"):
        env_vars["ADREVO_DEBUG_DIR"] = str(Path(debug_dir).resolve())
    runtime_env = {"env_vars": env_vars} if env_vars else None
    logger.info("Connecting to Ray")
    ray.init(address=address, runtime_env=runtime_env)
    logger.info("Ray connected")
    # Give SIGTERM the same stack unwinding as Ctrl-C so active batches can
    # signal Harbor and archive the results before Ray disconnects.
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
        logger.info("Closing Ray session")
        ray.shutdown()
        logger.info("Ray session closed")


@app.command()
def run(
    task_dir: Path = typer.Argument(..., exists=True, file_okay=False, resolve_path=True),
    config: Path | None = typer.Option(None, help="Python config relative to the task."),
    non_interactive: bool = typer.Option(False, help="Disable config selection prompts."),
    races: int | None = typer.Option(
        None, "--max-races", "--races", min=0,
        help="Total race budget across all tiers.",
    ),
    results_dir: Path | None = typer.Option(
        None, help="Base directory for results, grouped by task name."
    ),
    verbose: bool = typer.Option(False, help="Also show configured jobs and tier budgets."),
    ray_address: str | None = typer.Option(None, help="Ray cluster address."),
    ray_ip: str | None = typer.Option(None, help="Ray Client host."),
    ray_port: int = typer.Option(10001, min=1, max=65535),
    ray_debug: bool = typer.Option(
        False,
        help="Enable Ray debugging. Forward ADREVO_DEBUG_DIR to keep worker temp directories.",
    ),
) -> None:
    """Maximize a Harbor reward through tiered races and KNOWLEDGE.md distillation."""
    logger.info("Checking Docker and loading the project at {}", task_dir)
    if not docker_is_available():
        typer.echo("Error: Could not connect to the Docker daemon.", err=True)
        raise typer.Exit(code=1)
    settings = _load_project_config(task_dir, config, non_interactive)
    if races is not None:
        settings.max_races = races

    if ray_ip and ray_address:
        raise typer.BadParameter("Choose either --ray-address or --ray-ip.")
    if ray_ip:
        ray_address = f"ray://{ray_ip}:{ray_port}"

    if results_dir is not None:
        settings.archive = results_dir.resolve() / task_dir.name
    if settings.archive.exists():
        raise typer.BadParameter(f"Results directory already exists: {settings.archive}")

    # Check the benchmark and all jobs selected by the CLI overrides before
    # connecting to Ray or creating the run directory.
    try:
        logger.info("Validating the Harbor task and job YAMLs for {}", settings.task)
        validate_search(settings)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(f"Cannot start search. {exc}") from exc

    with _ray_session(ray_address, ray_debug):
        typer.echo(f"Archive: {settings.archive}")
        result = search(settings, verbose=verbose)
        if result.global_best_id is not None:
            typer.echo(f"Global best score: {result.global_best_score} at {result.root / 'global_best.tar.gz'}")
        else:
            typer.echo("No valid candidate.")
