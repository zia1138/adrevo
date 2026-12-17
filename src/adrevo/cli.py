"""Load the project's Python configuration and run Harbor evolution on Ray."""

import runpy
import signal
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import questionary
import ray
import typer

from adrevo.config import AdrevoConfig
from adrevo.project import resolve_paths
from adrevo.search import search

app = typer.Typer()


@app.callback()
def main() -> None:
    """Evolve Harbor tasks with Ray."""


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
    runtime_env = None
    if debug:
        runtime_env = {"env_vars": {"RAY_DEBUG": "1", "RAY_DEBUG_POST_MORTEM": "1"}}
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
        help="Total race budget across all tiers and campaigns.",
    ),
    campaigns: int | None = typer.Option(None, "--max-campaigns", "--campaigns", min=0),
    coordination: str | None = typer.Option(None, help="independent, peer or centralized"),
    workers: int | None = typer.Option(
        None, "--workers", "-w", min=1, help="Limit each tier to its first N worker slots."
    ),
    results_dir: Path | None = typer.Option(
        None, help="Base directory for results, grouped by task name."
    ),
    verbose: bool = typer.Option(False, help="Show race outcomes and distillation progress."),
    ray_address: str | None = typer.Option(None, help="Ray cluster address."),
    ray_ip: str | None = typer.Option(None, help="Ray Client host."),
    ray_port: int = typer.Option(10001, min=1, max=65535),
    ray_debug: bool = typer.Option(False, help="Enable Ray debugging."),
) -> None:
    """Maximize a Harbor reward through tiered races and AGENTS.md distillation."""
    settings = _load_project_config(task_dir, config, non_interactive)
    if races is not None:
        settings.max_races = races
    if campaigns is not None:
        settings.max_campaigns = campaigns
    if coordination is not None:
        settings.coordination = coordination
    # Cap slots in assignment order. For example, a limit of three on
    # [two cheap, two expensive] keeps two cheap workers and one expensive.
    if workers is not None:
        tiers = []
        for tier in settings.tiers:
            remaining = workers
            assignments = []
            for assignment in tier.assignments:
                copies = min(assignment.copies, remaining)
                assignments.append(replace(assignment, copies=copies))
                remaining -= copies
                if remaining == 0:
                    break
            tiers.append(replace(tier, assignments=tuple(assignments)))
        settings.tiers = tuple(tiers)

    if ray_ip and ray_address:
        raise typer.BadParameter("Choose either --ray-address or --ray-ip.")
    if ray_ip:
        ray_address = f"ray://{ray_ip}:{ray_port}"

    if results_dir is not None:
        settings.archive = results_dir.resolve() / task_dir.name
    if settings.archive.exists():
        raise typer.BadParameter(f"Results directory already exists: {settings.archive}")

    with _ray_session(ray_address, ray_debug):
        typer.echo(f"Archive: {settings.archive}")
        result = search(settings, verbose=verbose)
        if result.best:
            typer.echo(f"Best {settings.score_key}: {result.best_score} at {result.root / 'best.tar.gz'}")
        else:
            typer.echo("No valid candidate.")
        if result.guidance_id:
            typer.echo(f"Latest distillation: {result.path(result.guidance_id)}")
