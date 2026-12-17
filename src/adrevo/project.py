"""Resolve project paths and check the task and Harbor jobs before launching trials."""

import math
from dataclasses import replace
from pathlib import Path

import yaml
from harbor.models.job.config import JobConfig

from adrevo.config import AdrevoConfig


def resolve_paths(config: AdrevoConfig, root: Path) -> AdrevoConfig:
    """CLI paths are relative to the project. Direct Python calls use the cwd."""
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


def validate_search(config: AdrevoConfig) -> None:
    """Catch configuration mistakes before dispatching paid Harbor trials."""
    if not math.isfinite(config.distillation_seconds) or config.distillation_seconds <= 0:
        raise ValueError("Distillation timeout must be finite and positive")
    if not config.tiers or config.coordination not in ("independent", "peer", "centralized"):
        raise ValueError("Choose at least one tier and a supported coordination mode")
    if config.coordination == "centralized" and not config.strategy_generator_yaml:
        raise ValueError("Centralized coordination requires strategy_generator_yaml")
    for name in ("max_campaigns", "max_races", "coordination_rounds"):
        value = getattr(config, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not math.isfinite(config.coordination_seconds) or config.coordination_seconds <= 0:
        raise ValueError("Coordination timeout must be finite and positive")
    if not config.score_key or not config.valid_key or config.score_key == config.valid_key:
        raise ValueError("Choose distinct score_key and valid_key rewards")
    if not (config.base_task / "environment/app").is_dir():
        raise ValueError("Place the initial workspace in environment/app/")
    for folder in ("environment", "tests", "solution"):
        if config.archive.is_relative_to(config.base_task / folder):
            raise ValueError(f"The archive must be outside the task's {folder} directory")
    for name in ("instruction.md", "task.toml", "environment/Dockerfile", "tests/test.sh"):
        if not (config.base_task / name).is_file():
            raise ValueError(f"Missing base task file {config.base_task / name}")

    # The same YAML can fill many slots across tiers. Validate each file
    # once, including the distiller even if only the first tier is configured.
    templates = {config.distiller_yaml}
    if config.coordination == "centralized":
        templates.add(config.strategy_generator_yaml)
    for tier in config.tiers:
        if not tier.name or Path(tier.name).name != tier.name or not tier.assignments:
            raise ValueError("Each tier needs a simple name and at least one assignment")
        if tier.stop_policy not in ("first_win", "grace", "finish"):
            raise ValueError(f"Unknown stop policy for {tier.name}")
        limits = (tier.race_seconds, tier.grace_seconds, tier.min_gain)
        if any(not math.isfinite(v) or v < 0 for v in limits) or not tier.race_seconds:
            raise ValueError(f"Invalid deadline, grace period or gain for {tier.name}")
        counts = [tier.failed_races, *(a.copies for a in tier.assignments)]
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError(f"{tier.name} needs positive integer failure and copy counts")
        templates.update(a.job_yaml for a in tier.assignments)

    for path in templates:
        validate_job(path)


def validate_job(path: Path) -> None:
    """Ask Harbor to parse the template and require a fresh trial with verification."""
    job = JobConfig.model_validate(load_template(path))
    if job.verifier.disable or job.install_only or job.source_jobs:
        raise ValueError(f"{path} must run an agent and verifier in a new trial")
