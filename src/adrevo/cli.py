"""Load the project's Python configuration and run Harbor evolution on Ray."""

import runpy
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import questionary
import ray
import typer

from adrevo.config import AdrevoConfig, validate_adrevo
from adrevo.driver import AdrevoDriver

app = typer.Typer()


@app.callback()
def main() -> None:
    """Evolve Harbor tasks with Ray."""


def _load_project_config(
    task_dir: Path, config: Path | None, non_interactive: bool
) -> AdrevoConfig:
    """Resolve a project's Python configuration and call its factory once.

    An explicit path wins. Otherwise discover config.py and config_*.py in
    the task directory. A single match is automatic, and multiple matches
    require a selection. A bare Harbor task can use the built-in defaults.
    """
    if config is None:
        candidates = [task_dir / "config.py", *sorted(task_dir.glob("config_*.py"))]
        choices = [path.name for path in candidates if path.is_file()]
        if not choices:
            # A previously exported Harbor task ZIP can run with the defaults.
            return AdrevoConfig()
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
        factory = runpy.run_path(str(path)).get("get_adrevo_config")
        if not callable(factory):
            raise ValueError("Define get_adrevo_config() in the config file.")
        settings : AdrevoConfig = factory()
        validate_adrevo(settings)
        return settings
    except Exception as exc:
        raise typer.BadParameter(f"Invalid configuration in {path}: {exc}") from exc


@app.command()
def run(
    task_dir: Path = typer.Argument(..., exists=True, file_okay=False, resolve_path=True),
    config: Path | None = typer.Option(None, help="Python config relative to the task."),
    non_interactive: bool = typer.Option(False, help="Disable config selection prompts."),
    generations: int | None = typer.Option(
        None, "--generations", "-g", min=0, help="Total parent claims after the nop baseline."
    ),
    workers: int | None = typer.Option(None, "--workers", "-w", min=1),
    results_dir: Path | None = typer.Option(
        None, help="Base directory for results, grouped by task name."
    ),
    minimize: bool | None = typer.Option(None, "--minimize/--maximize"),
    verbose: bool = typer.Option(False, help="Show worker claims and preemptions."),
    ray_address: str | None = typer.Option(None, help="Ray cluster address."),
    ray_ip: str | None = typer.Option(None, help="Ray Client host."),
    ray_port: int = typer.Option(10001, min=1, max=65535),
    ray_debug: bool = typer.Option(False, help="Enable Ray debugging."),
) -> None:
    """Evolve a Harbor task with parallel workers, job escalation and backtracking."""
    settings = _load_project_config(task_dir, config, non_interactive)
    # Preserve the project's settings for every option the caller omitted.
    # Explicit values such as --generations 0 and --maximize still override it.
    if generations is not None:
        settings = replace(settings, max_generations=generations)
    if workers is not None:
        settings = replace(settings, num_agent_workers=workers)
    if minimize is not None:
        settings = replace(settings, maximize_combined_score=not minimize)

    if ray_ip and ray_address:
        raise typer.BadParameter("Choose either --ray-address or --ray-ip.")
    if ray_ip:
        ray_address = f"ray://{ray_ip}:{ray_port}"

    base = results_dir or Path(datetime.now().strftime("results_%Y%m%d_%H%M%S"))
    output = base.resolve() / task_dir.name
    if output.exists():
        raise typer.BadParameter(f"Results directory already exists: {output}")

    driver = AdrevoDriver(settings, task_dir, output, verbose=verbose)
    runtime_env = None
    if ray_debug:
        runtime_env = {"env_vars": {"RAY_DEBUG": "1", "RAY_DEBUG_POST_MORTEM": "1"}}
    # The CLI owns the Ray connection. The driver finishes its final checkpoint
    # while the database actor is still reachable through this connection.
    ray.init(address=ray_address, runtime_env=runtime_env)
    try:
        best = driver.run_ray()
        typer.echo(f"Best task: {best}")
    finally:
        ray.shutdown()
