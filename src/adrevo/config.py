"""Settings for the project's get_adrevo_config() function."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Assignment:
    """Allocate this many parallel worker slots to a reusable Harbor job."""

    job_yaml_path: Path  # Harbor JobConfig YAML defining one agent and its settings.
    copies: int  # Number of parallel workers using this job in each race.


@dataclass(frozen=True)
class Transition:
    """Choose the next worker group and independently update knowledge or code."""

    tier: str  # Next tier by name. Use the current name to stay in this tier.
    # "race" appends new findings from the latest race. "history" rewrites the
    # notes using all races across tiers and restarts. "none" skips distillation.
    distill: Literal["none", "race", "history"] = "race"
    # Restore the starter files and clear the score, keeping the latest KNOWLEDGE.md.
    restart: bool = False


@dataclass(frozen=True)
class Tier:
    """Run a group of workers with its own race limits and transitions."""

    name: str  # Unique name used by start_tier and transitions.
    assignments: tuple[Assignment, ...]  # Jobs in worker order, expanded by copies.

    # Take this transition on the first valid score or a strict improvement
    # over the current implementation, even if the global best is higher.
    on_progress: Transition
    # Each tie, regression or race without a valid result advances one step.
    # Repeat the final step until progress, a restart or a tier change resets the sequence.
    on_stagnation: tuple[Transition, ...]

    race_seconds: float = 3600  # Optimization time budget after planning.
    grace_seconds: float = 300  # Extra time after a win, capped by the race deadline.
    # On the first improvement, request a stop immediately (first_win), allow
    # up to grace_seconds (grace), or keep the original deadline (finish).
    stop_policy: Literal["first_win", "grace", "finish"] = "grace"

    def job_yaml_paths(self) -> list[Path]:
        """Return one job YAML path per slot, repeating each path by its copy count.

        The index is the worker ID throughout planning and optimization.
        """
        return [a.job_yaml_path for a in self.assignments for _ in range(a.copies)]


@dataclass
class AdrevoConfig:
    """Return one instance from get_adrevo_config() in the project's config.py.

    Tier names connect worker groups in a directed graph. Their order in
    the tuple has no effect on which jobs run.
    """

    task: Path  # Shared Harbor task with starter files in environment/app/.
    planner_job_yaml_path: Path  # One portfolio of strategies per race.
    distiller_job_yaml_path: Path  # Consolidate optimizer notes on selected transitions.
    archive: Path  # New directory on the driver for job bundles and search state.

    start_tier: str  # Name of the tier that runs the first race.
    tiers: tuple[Tier, ...]  # Optimizer groups and their transition rules.
    max_races: int = 100  # Total races across all tiers and restarts.

    # The driver archives every planner and distiller attempt. It retries
    # incomplete output with corrective instructions and stops on exhaustion.
    # Optimizers retry execution errors inside the worker. Only the final
    # attempt is archived, and an exhausted slot leaves its peers running.
    planner_attempts: int = 3  # Maximum planner jobs per race, including the first attempt.
    distiller_attempts: int = 3  # Maximum jobs per distillation, including the first attempt.
    optimizer_attempts: int = 2  # Maximum Harbor attempts within each optimizer's Ray task.
