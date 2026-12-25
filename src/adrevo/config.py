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
    """Choose the next worker group and independently update guidance or code."""

    tier: str  # Next tier by name. Use the current name to stay in this tier.
    # Consolidate optimization notebooks from the latest race or all completed
    # races, including earlier tiers and runs before a restart. "none" skips it.
    distill: Literal["none", "race", "history"] = "none"
    # Restore the starter code and clear its score, keeping the latest AGENTS.md.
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
    # Repeat the final step until progress or a tier change resets the sequence.
    on_stagnation: tuple[Transition, ...]

    race_seconds: float = 3600  # Optimization time budget after coordination.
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

    base_task: Path  # Harbor task root with starter files in environment/app/.
    archive: Path  # New directory on the driver for trial bundles and search state.

    start_tier: str  # Name of the tier that runs the first race.
    tiers: tuple[Tier, ...]  # All worker groups and their transition rules.
    distiller_job_yaml_path: Path  # Harbor job that turns race history into AGENTS.md.
    distillation_seconds: float = 900  # Agent time limit per distillation trial.
    # Total race budget across all tiers and restarts. A race can run many trials.
    max_races: int = 100

    # All tiers use one policy. Independent workers propose their own strategies,
    # peers then revise proposals together, and a centralized agent plans all slots.
    coordination: Literal["independent", "peer", "centralized"] = "peer"
    # Peer revision rounds after initial proposals. Skipped for a single worker.
    coordination_rounds: int = 2
    # Agent time limit for each planning trial, separate from race_seconds.
    coordination_seconds: float = 120
    # Harbor job that proposes one strategy per worker. Required in centralized mode.
    strategy_generator_job_yaml_path: Path | None = None
