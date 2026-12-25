"""Planning strategies and JSON records for races and archived Harbor trials."""

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict


TrialKind = Literal["propose", "negotiate", "portfolio", "optimize", "distill"]


@dataclass(frozen=True)
class Strategy:
    """An optimizer's instructions and the planning trial that produced them."""

    text: str  # One worker's proposal, revision or portfolio entry.
    trial_id: str  # Shared across workers when one portfolio supplies all strategies.


class TrialMetadata(TypedDict):
    """One Harbor invocation, stored in adrevo_metadata.json and trials.jsonl."""

    # Assigned by the driver before submission.
    id: str  # Adrevo trial ID, e.g. 000002-optimize.
    kind: TrialKind  # Operation this worker performs, such as propose or optimize.
    job_yaml_name: str  # Filename of the reusable Harbor job YAML.
    coordination: str  # Run-wide planning mode (independent, peer or centralized).
    worker_id: int  # Zero-based slot within the batch.
    round_number: int | None  # Zero-based negotiation round, otherwise None.
    score: float | None  # Metric used for ranking. None unless optimization passed.

    # Race trials share a starting point. Distillation spans multiple races.
    race: NotRequired[int]  # One-based race number, matching RaceSummary.number.
    tier: NotRequired[str]  # Name of the worker group selected for this race.
    parent_id: NotRequired[str | None]  # Incumbent's Adrevo trial ID, or None on a fresh start.
    parent_score: NotRequired[float | None]  # Score to beat, or None without a scored parent.
    strategy_id: NotRequired[str]  # Optimizer only. ID of the trial that supplied its strategy.
    strategy: NotRequired[str]  # Assigned hypothesis, even if the optimizer changed course.
    races: NotRequired[list[int]]  # Distiller only. Race numbers included in its history.

    # Populated during execution. Early failures can leave fields absent.
    elapsed_sec: NotRequired[float]  # Harbor runtime including teardown, in seconds.
    exit_code: NotRequired[int | None]  # Harbor subprocess return code, if available.
    interrupted: NotRequired[bool]  # Worker sent SIGINT. A verified result may still exist.
    status: NotRequired[str]  # Execution outcome. "verified" can include a rejected solution.
    error: NotRequired[str]  # Exception message when status is "worker_error".

    # Nullable Harbor result fields are None when unavailable.
    harbor_trial_id: NotRequired[str | None]  # Harbor's UUID, distinct from Adrevo's id.
    harbor_trial_dir: NotRequired[str | None]  # Folder containing result.json in the tarball.
    agent: NotRequired[str | None]  # Agent harness name reported by Harbor.
    model: NotRequired[str | None]  # Model name reported by the harness.
    cost_usd: NotRequired[float | None]  # Harbor's total token cost in US dollars.
    rewards: NotRequired[dict[str, float] | None]  # Finite verifier metrics before scoring.
    workspace_valid: NotRequired[bool]  # Collected /app contains at least one regular file.


class RaceSummary(TypedDict):
    """One race outcome and the search decision recorded in search.json."""

    number: int  # One-based across all tiers and restarts.
    tier: str  # Name of the tier that ran this race.
    incumbent_score: float | None  # Starting score, or None before the first win or after restart.
    winner: str | None  # Highest-scoring trial's Adrevo ID, or None if no trial qualified.
    score: float | None  # Winner's score, even if below the incumbent. None without a winner.
    improved: bool  # Winner established the first score or strictly beat the incumbent.
    stop_reason: str  # Monitoring ended with all_finished, deadline, first_win or grace.
    stop_policy: str  # Configured response to progress (first_win, grace or finish).
    race_seconds: float  # Original time budget for monitoring the submitted optimizers.
    grace_seconds: float  # Maximum wait after progress, capped by the original deadline.

    # Search adds the decision after ranking, before any paid distillation.
    # Consecutive misses in this tier, including repeats of the final action.
    consecutive_failures: NotRequired[int]
    # Every completed race takes either the progress action or a stagnation step.
    trigger: NotRequired[Literal["progress", "stagnation"]]
    stagnation_step: NotRequired[int]  # One-based position in the tier's on_stagnation sequence.
    # Destination tier, distillation scope and whether to restore starter code.
    transition: NotRequired[dict[str, str | bool]]
    # Adrevo ID of the distillation trial that installed AGENTS.md after this race.
    distillation_id: NotRequired[str]
