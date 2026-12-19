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
from harbor.constants import MAIN_SERVICE_NAME
from harbor.models.job.config import JobConfig
from harbor.models.task import artifacts as harbor_artifacts
from harbor.models.task.config import TaskConfig

from adrevo import harbor
from adrevo.config import AdrevoConfig, Transition
from adrevo.search import search

app = typer.Typer()


@app.callback()
def main() -> None:
    """Evolve Harbor tasks with Ray."""


def resolve_paths(config: AdrevoConfig, root: Path) -> AdrevoConfig:
    """Resolve task, archive and job paths relative to the supplied project root."""
    def absolute(path: Path) -> Path:
        return (root / path).resolve()

    tiers = []
    for tier in config.tiers:
        assignments = tuple(
            replace(a, job_yaml=absolute(a.job_yaml)) for a in tier.assignments
        )
        tiers.append(replace(tier, assignments=assignments))
    generator = config.strategy_generator_yaml
    return replace(
        config,
        base_task=absolute(config.base_task),
        archive=absolute(config.archive),
        tiers=tuple(tiers),
        distiller_yaml=absolute(config.distiller_yaml),
        strategy_generator_yaml=absolute(generator) if generator else None,
    )


def validate_base_task(root: Path) -> None:
    """Check the benchmark once before creating a search archive."""
    if not (root / "environment/app").is_dir():
        raise ValueError("Place the initial workspace in environment/app/")
    for name in ("instruction.md", "task.toml", "environment/Dockerfile", "tests/test.sh"):
        if not (root / name).is_file():
            raise ValueError(f"Missing base task file {root / name}")

    # Every optimizer and nop snapshot relies on the same collected workspace.
    path = root / "task.toml"
    config = TaskConfig.model_validate_toml(path.read_text())
    for artifact in harbor_artifacts.normalize_artifact_entries(config.artifacts):
        if harbor_artifacts.effective_artifact_service(artifact) != MAIN_SERVICE_NAME:
            continue
        if artifact.source.rstrip("/") == "/app":
            if artifact.destination not in (None, "app"):
                raise ValueError(f"{path} must collect /app at artifacts/app")
            return
    raise ValueError(f'{path} must declare [[artifacts]] with source = "/app"')


def validate_job(path: Path) -> None:
    """Ask Harbor to parse the template and require a fresh trial with verification."""
    job = JobConfig.model_validate(harbor.load_template(path))
    if job.verifier.disable or job.install_only or job.source_jobs:
        raise ValueError(f"{path} must run an agent and verifier in a new trial")


def validate_search(config: AdrevoConfig) -> None:
    """Catch configuration mistakes before dispatching paid Harbor trials."""
    if not math.isfinite(config.distillation_seconds) or config.distillation_seconds <= 0:
        raise ValueError("Distillation timeout must be finite and positive")
    if not config.tiers or config.coordination not in ("independent", "peer", "centralized"):
        raise ValueError("Choose at least one tier and a supported coordination mode")
    if config.coordination == "centralized" and not config.strategy_generator_yaml:
        raise ValueError("Centralized coordination requires strategy_generator_yaml")
    for name in ("max_races", "coordination_rounds"):
        value = getattr(config, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not math.isfinite(config.coordination_seconds) or config.coordination_seconds <= 0:
        raise ValueError("Coordination timeout must be finite and positive")
    if not config.score_key or not config.valid_key or config.score_key == config.valid_key:
        raise ValueError("Choose distinct score_key and valid_key rewards")
    validate_base_task(config.base_task)
    for folder in ("environment", "tests", "solution"):
        if config.archive.is_relative_to(config.base_task / folder):
            raise ValueError(f"The archive must be outside the task's {folder} directory")

    names = {tier.name for tier in config.tiers}
    if len(names) != len(config.tiers):
        raise ValueError("Tier names must be unique")
    if config.start_tier not in names:
        raise ValueError(f"Unknown start tier: {config.start_tier}")

    # The same YAML can fill many slots across tiers. Validate each file
    # once, including the distiller even if only the first tier is configured.
    templates = {config.distiller_yaml}
    if config.coordination == "centralized":
        templates.add(config.strategy_generator_yaml)
    for tier in config.tiers:
        if not tier.name or Path(tier.name).name != tier.name or not tier.assignments:
            raise ValueError("Each tier needs a simple name and at least one assignment")
        if not tier.on_stagnation:
            raise ValueError(f"{tier.name} needs at least one stagnation transition")
        for action in (tier.on_progress, *tier.on_stagnation):
            if not isinstance(action, Transition) or action.tier not in names:
                raise ValueError(f"Invalid transition from {tier.name}: {action!r}")
            if type(action.distill) is not bool or type(action.restart) is not bool:
                raise ValueError(f"{tier.name} needs boolean distill and restart flags")
        if tier.stop_policy not in ("first_win", "grace", "finish"):
            raise ValueError(f"Unknown stop policy for {tier.name}")
        limits = (tier.race_seconds, tier.grace_seconds)
        if any(not math.isfinite(v) or v < 0 for v in limits) or not tier.race_seconds:
            raise ValueError(f"Invalid deadline or grace period for {tier.name}")
        counts = [tier.failed_races, *(a.copies for a in tier.assignments)]
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError(f"{tier.name} needs positive integer failure and copy counts")
        templates.update(a.job_yaml for a in tier.assignments)

    for path in templates:
        validate_job(path)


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
    ray.init(address=address, runtime_env=runtime_env)
    # Give SIGTERM the same stack unwinding as Ctrl-C so active batches can
    # signal Harbor and archive the results before Ray disconnects.
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
        ray.shutdown()


@app.command()
def run(
    task_dir: Path = typer.Argument(..., exists=True, file_okay=False, resolve_path=True),
    config: Path | None = typer.Option(None, help="Python config relative to the task."),
    non_interactive: bool = typer.Option(False, help="Disable config selection prompts."),
    races: int | None = typer.Option(
        None, "--max-races", "--races", min=0,
        help="Total race budget across all tiers.",
    ),
    coordination: str | None = typer.Option(None, help="independent, peer or centralized"),
    results_dir: Path | None = typer.Option(
        None, help="Base directory for results, grouped by task name."
    ),
    verbose: bool = typer.Option(False, help="Show race outcomes and distillation progress."),
    ray_address: str | None = typer.Option(None, help="Ray cluster address."),
    ray_ip: str | None = typer.Option(None, help="Ray Client host."),
    ray_port: int = typer.Option(10001, min=1, max=65535),
    ray_debug: bool = typer.Option(
        False,
        help="Enable Ray debugging. Forward ADREVO_DEBUG_DIR to keep worker temp directories.",
    ),
) -> None:
    """Maximize a Harbor reward through tiered races and AGENTS.md distillation."""
    settings = _load_project_config(task_dir, config, non_interactive)
    if races is not None:
        settings.max_races = races
    if coordination is not None:
        settings.coordination = coordination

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
        validate_search(settings)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(f"Cannot start search. {exc}") from exc

    with _ray_session(ray_address, ray_debug):
        typer.echo(f"Archive: {settings.archive}")
        result = search(settings, verbose=verbose)
        if result.best:
            typer.echo(f"Best {settings.score_key}: {result.best_score} at {result.root / 'best.tar.gz'}")
        else:
            typer.echo("No valid candidate.")
