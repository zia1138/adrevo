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
class Transition:
    """Choose the next worker group and independently update guidance or code."""

    tier: str  # Name the current tier to stay with the same workers.
    distill: bool = False  # Write new AGENTS.md from all completed races.
    restart: bool = False  # Return to starter code, keeping the active AGENTS.md.


@dataclass(frozen=True)
class Tier:
    """Run a group of workers with its own race limits and transitions.

    A first win can end the race immediately, shorten the remaining time to
    grace_seconds, or leave the original deadline in place (finish).
    """

    name: str
    assignments: tuple[Assignment, ...]
    on_progress: Transition  # Triggered by any strict incumbent improvement.
    # Consecutive stalls within a tier advance this sequence, repeating
    # its last action. Progress or a change of tier resets the sequence.
    on_stagnation: tuple[Transition, ...]
    race_seconds: float = 3600
    grace_seconds: float = 300
    stop_policy: Literal["first_win", "grace", "finish"] = "grace"
    # Count consecutive races without a score improvement, including races
    # where no worker returned a valid implementation.
    failed_races: int = 2

    def workers(self) -> list[Path]:
        """Keep slot order stable from proposals through archived results."""
        return [a.job_yaml for a in self.assignments for _ in range(a.copies)]


@dataclass
class AdrevoConfig:
    """Return one instance from get_adrevo_config() in the project's config.py.

    Tier names connect worker groups in a directed graph. Their order in
    the tuple has no effect on which jobs run.
    """

    # base_task contains the Harbor task with its starter code in environment/app.
    # archive is a new directory on the driver. Ray transports the task and results.
    base_task: Path
    archive: Path

    start_tier: str
    tiers: tuple[Tier, ...]
    distiller_yaml: Path
    distillation_seconds: float = 900
    # Count races across all transitions, including self-loops and restarts.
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
