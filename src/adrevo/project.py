"""Load Harbor templates and validate individual tasks and jobs."""

from pathlib import Path

import yaml
from harbor.constants import MAIN_SERVICE_NAME
from harbor.models.job.config import JobConfig
from harbor.models.task.artifacts import effective_artifact_service, normalize_artifact_entries
from harbor.models.task.config import TaskConfig


def load_template(path: Path) -> dict:
    """Read fresh settings for one worker from a reusable Harbor v2 template.

    Runners customize the returned mapping in place. Reloading it isolates
    changes such as the shorter timeout used for a proposal when the same
    template also drives optimization.
    """
    job = yaml.safe_load(path.read_text())
    if not isinstance(job, dict) or job.get("schema_version") != 2:
        raise ValueError(f"{path} must be a Harbor v2 job")
    agents = job.get("agents")
    if not isinstance(agents, list) or len(agents) != 1 or not isinstance(agents[0], dict):
        raise ValueError(f"{path} must define exactly one agent")
    if not (agents[0].get("name") or agents[0].get("import_path")):
        raise ValueError(f"{path} needs an agent name or import_path")
    return job


def validate_base_task(task: Path) -> None:
    """Check the benchmark once before creating a search archive."""
    if not (task / "environment/app").is_dir():
        raise ValueError("Place the initial workspace in environment/app/")
    for name in ("instruction.md", "task.toml", "environment/Dockerfile", "tests/test.sh"):
        if not (task / name).is_file():
            raise ValueError(f"Missing base task file {task / name}")

    # Every optimizer and nop snapshot relies on the same collected workspace.
    path = task / "task.toml"
    config = TaskConfig.model_validate_toml(path.read_text())
    for artifact in normalize_artifact_entries(config.artifacts):
        if effective_artifact_service(artifact) != MAIN_SERVICE_NAME:
            continue
        if artifact.source.rstrip("/") == "/app":
            if artifact.destination not in (None, "app"):
                raise ValueError(f"{path} must collect /app at artifacts/app")
            return
    raise ValueError(f'{path} must declare [[artifacts]] with source = "/app"')


def validate_job(path: Path) -> None:
    """Ask Harbor to parse the template and require a fresh trial with verification."""
    job = JobConfig.model_validate(load_template(path))
    if job.verifier.disable or job.install_only or job.source_jobs:
        raise ValueError(f"{path} must run an agent and verifier in a new trial")
