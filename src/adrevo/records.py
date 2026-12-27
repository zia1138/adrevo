"""Planning strategies and JSON records for races and archived Harbor jobs."""

from typing import Literal, NotRequired, TypedDict


JobKind = Literal["planner", "optimizer", "distiller"]


class JobMetadata(TypedDict):
    """Follow a single job from the driver to the Ray worker and back.

    Archive.create_metadata() assigns the Adrevo ID and input provenance.
    On the worker, harbor.execute() mutates the
    record as Harbor writes jobs/<job>/<trial>/ beneath the task root.
    The directory names locate files. The trial's result.json supplies its UUID.

    The worker embeds the completed record in adrevo_metadata.json and returns
    a separate copy so the driver can inspect scores without opening the tarball.
    Archive.save_job() keeps the driver's copy in job_history.
    """

    # Assigned by the driver before submission.
    id: str  # Adrevo job ID, e.g. 000002-optimizer.
    kind: JobKind  # Operation this worker performs, planner, optimizer or distiller.
    job_yaml_name: str  # Filename of the reusable Harbor job YAML.
    worker_id: NotRequired[int]  # Optimizer slot and matching output/<slot>.md.
    score: float | None  # Metric used for ranking. None unless optimization passed.

    # Race jobs share a starting point. Distillation spans multiple races.
    race: NotRequired[int]  # One-based race number, matching RaceSummary.number.
    tier: NotRequired[str]  # Name of the worker group selected for this race.
    parent_id: NotRequired[str | None]  # Incumbent's Adrevo job ID, or None on a fresh start.
    parent_score: NotRequired[float | None]  # Score to beat, or None without a scored parent.
    planner_attempt: NotRequired[int]  # One-based planning attempt within this race.
    distiller_attempt: NotRequired[int]  # One-based attempt for this distillation.
    optimizer_attempt: NotRequired[int]  # Final Harbor attempt number for this slot, starting at 1.
    retry_of: NotRequired[str]  # Previous planner or distiller job ID, only on retries.
    planner_id: NotRequired[str]  # Optimizer only. Planner job that completed the portfolio.
    strategy: NotRequired[str]  # Assigned hypothesis, even if the optimizer changed course.
    races: NotRequired[list[int]]  # Planner or distiller. Races included in /app/history/.

    # Populated during execution. Early failures can leave fields absent.
    elapsed_sec: NotRequired[float]  # Harbor runtime including teardown, in seconds.
    exit_code: NotRequired[int | None]  # Harbor subprocess return code, if available.
    interrupted: NotRequired[bool]  # Worker requested SIGTERM. A verified result may still exist.
    status: NotRequired[str]  # Execution outcome. "verified" can include a rejected solution.
    retryable_error: NotRequired[bool]  # Harbor permits retrying the unverified trial's errors.
    error: NotRequired[str]  # Exception message when status is "worker_error".

    # Paths are relative to the archived job. Output paths can be missing on interruption.
    task_environment: str  # Input directory relative to the job root, normally environment/.
    trial_artifacts: str | None  # jobs/<job>/<trial>/artifacts if found beside result.json.
    harbor_job_dir: NotRequired[str | None]  # Native jobs/<job> directory within this archive.
    harbor_trial_id: NotRequired[str | None]  # UUID from the trial's result.json field id.
    harbor_trial_dir: NotRequired[str | None]  # jobs/<job>/<trial>, the parent of result.json.
    agent: NotRequired[str | None]  # Agent harness name reported by Harbor.
    model: NotRequired[str | None]  # Model name reported by the harness.
    cost_usd: NotRequired[float | None]  # Harbor's total token cost in US dollars.
    rewards: NotRequired[dict[str, float] | None]  # Finite verifier metrics before scoring.
    app_artifacts_valid: NotRequired[bool]  # Collected /app contains at least one regular file.


class RaceSummary(TypedDict):
    """One race outcome and the search decision recorded in search.json."""

    number: int  # One-based across all tiers and restarts.
    tier: str  # Name of the tier that ran this race.
    planner_id: str  # Planner job that completed the portfolio for this race.
    optimizer_ids: list[str]  # One final job per slot in submission order.
    incumbent_score: float | None  # Starting score, or None before the first win or after restart.
    winner: str | None  # Highest-scoring job's Adrevo ID, or None if no job qualified.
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
    # Adrevo ID of the distillation job that installed KNOWLEDGE.md after this race.
    distillation_id: NotRequired[str]
