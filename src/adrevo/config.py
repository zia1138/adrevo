"""Settings for the project's get_adrevo_config() function."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Assignment:
    """Allocate this many parallel worker slots to a reusable Harbor job."""

    job_yaml: Path
    copies: int


@dataclass(frozen=True)
class Tier:
    """Repeat races from the incumbent until consecutive failures exhaust this tier.

    A first win can end the race immediately, shorten the remaining time to
    grace_seconds, or leave the original deadline in place (finish).
    """

    name: str
    assignments: tuple[Assignment, ...]
    race_seconds: float = 3600
    grace_seconds: float = 300
    stop_policy: Literal["first_win", "grace", "finish"] = "grace"
    # Count consecutive races without a qualifying gain, including races
    # where no worker returned a valid implementation.
    failed_races: int = 2
    # At a score of 200, a min_gain of 0.01 requires a score of at least 202.
    min_gain: float = 0.01

    def workers(self) -> list[Path]:
        """Keep slot order stable from proposals through archived results."""
        return [a.job_yaml for a in self.assignments for _ in range(a.copies)]


@dataclass
class AdrevoConfig:
    """Return one instance from get_adrevo_config() in the project's config.py.

    List tiers in execution order. Each assignment names a Harbor job YAML
    that selects one agent and its settings. Changing assignments between
    tiers lets a project escalate models, time budgets or parallelism.
    """

    # base_task contains the Harbor task with its starter code in environment/app.
    # archive is a new directory on the driver. Ray transports the task and results.
    base_task: Path
    archive: Path

    # A stagnant tier distills AGENTS.md for the next fresh workspace.
    tiers: tuple[Tier, ...]
    distiller_yaml: Path
    distillation_seconds: float = 900
    # A campaign visits every tier once. max_races caps the whole search,
    # counting each group of competing optimizers as one race.
    max_campaigns: int = 3
    max_races: int = 100

    # Every tier uses the same strategy coordination policy.
    coordination: Literal["independent", "peer", "centralized"] = "peer"
    # Only peer mode negotiates. Each round follows the initial proposals.
    coordination_rounds: int = 2
    # Agent time limit for each planning trial, separate from race_seconds.
    coordination_seconds: float = 120
    strategy_generator_yaml: Path | None = None  # Only used in centralized mode.
    auxiliary_image: str = "python:3.12-bookworm"

    # Accept /app with valid_key == 1 and maximize score_key.
    score_key: str = "throughput"
    valid_key: str = "valid"
