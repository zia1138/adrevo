"""Records for archived Harbor jobs and search decisions.

For optimizers, follow a submission through four checks:

    Verified   Harbor reported usable verifier rewards, even for a rejection.
    Valid      The benchmark reported valid=1.
    Scored     A valid submission has a finite reward and a collected app.
    Improved   The winning score beats the incumbent or establishes the first verified score.

A race winner can tie or fall below the incumbent. After a restart, an
improvement can still fall below the global best.
"""

from typing import Literal, NotRequired, TypedDict


JobKind = Literal["planner", "optimizer", "distiller"]

# Harbor execution outcomes. Optimizers never retry an interrupted job,
# even if a result was written before shutdown. Planner and distiller
# drivers validate their own deliverables after archiving the job.
JobStatus = Literal[
    "verified",                # Usable rewards, including rejected implementations.
    "unverified",              # Retry only when Harbor marks the errors retryable.
    "missing_result",          # No result.json after launch. Retryable.
    "invalid_result",          # Unreadable trial result. Retryable.
    "worker_error",            # Execution or result processing failed. Retryable by optimizers.
    "interrupted",             # Stopped without a result. No retry.
    "cancelled_before_start",  # Harbor never launched. No retry.
]


class JobMetadata(TypedDict):
    """Follow a single job from the driver to the Ray worker and back.

    Archive.create_metadata() assigns the adrevo ID and input provenance.
    On the worker, harbor.execute() updates the record as Harbor writes
    jobs/<job>/<trial>/ beneath the task root.
    The directory names locate files. The trial's result.json supplies its UUID.

    The worker embeds the completed record in adrevo_metadata.json and returns
    a separate copy so the driver can inspect scores without opening the tarball.
    Archive.save_job() keeps the driver's copy in job_history.
    """

    # Assigned by the driver before submission.
    id: str  # adrevo job ID, e.g. 000002-optimizer.
    kind: JobKind  # Operation this worker performs, planner, optimizer or distiller.
    job_yaml_name: str  # Filename of the reusable Harbor job YAML.
    worker_id: NotRequired[int]  # Optimizer slot and matching output/<slot>.md.
    score: float | None  # Metric used for ranking. None unless optimization passed.

    # Race jobs share a starting point. Distillation spans multiple races.
    race: NotRequired[int]  # One-based race number, matching RaceSummary.number.
    tier: NotRequired[str]  # Name of the worker group selected for this race.
    parent_id: NotRequired[str | None]  # Incumbent's adrevo job ID, or None on a fresh start.
    parent_score: NotRequired[float | None]  # Score to beat, or None without a scored parent.
    global_best_score: NotRequired[float | None]  # Run-wide reference when planning or optimizing.
    # Planner and distiller attempts each get a job ID. An optimizer slot
    # keeps one ID and reports only the final attempt from its Ray worker.
    attempt: int  # One-based Harbor attempt for this assignment.
    retry_of: NotRequired[str]  # Previous planner or distiller job ID, only on retries.
    planner_id: NotRequired[str]  # Optimizer only. Planner job that completed the portfolio.
    strategy: NotRequired[str]  # Assigned hypothesis, even if the optimizer changed course.
    races: NotRequired[list[int]]  # Planner or distiller. Races included in /app/history/.

    # Populated during execution. Early failures can leave fields absent.
    elapsed_sec: NotRequired[float]  # Harbor runtime including teardown, in seconds.
    exit_code: NotRequired[int | None]  # Harbor subprocess return code, if available.
    interrupted: NotRequired[bool]  # Worker requested SIGTERM. A verified result may still exist.
    status: NotRequired[JobStatus]  # Execution outcome, independent of the optimization score.
    retryable_error: NotRequired[bool]  # Harbor permits retrying the unverified trial's errors.
    error: NotRequired[str]  # Exception message when status is "worker_error".

    # Paths are relative to the archived job. Output paths can be missing on interruption.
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

    # Inputs known before optimizer submission.
    number: int  # One-based across all tiers and restarts.
    tier: str  # Name of the tier that ran this race.
    planner_id: str  # Planner job that completed the portfolio for this race.
    incumbent_score: float | None  # Starting score, or None before the first win or after restart.
    stop_policy: str  # Configured response to progress (first_win, grace or finish).
    race_seconds: float  # Original time budget for monitoring the submitted optimizers.
    grace_seconds: float  # Maximum wait after progress, capped by the original deadline.

    # race() ranks the collected jobs, including verified results from teardown.
    optimizer_ids: list[str]  # One final job per slot in submission order.
    winner: str | None  # Highest-scoring job's adrevo ID, or None if no job qualified.
    score: float | None  # Winner's score, even if below the incumbent. None without a winner.
    improved: bool  # Winner established the first score or strictly beat the incumbent.
    stop_reason: str  # Monitoring ended with all_finished, deadline, first_win or grace.

    # search() records its decision before running any distillation or restart.
    # Consecutive misses in this tier, including repeats of the final action.
    consecutive_failures: NotRequired[int]
    # Every completed race takes either the progress action or a stagnation step.
    trigger: NotRequired[Literal["progress", "stagnation"]]
    stagnation_step: NotRequired[int]  # One-based position in the tier's on_stagnation sequence.
    # Destination tier, distillation scope and whether to restore starter files.
    transition: NotRequired[dict[str, str | bool]]

    # distill() records a validated result, including an explicit no-change result.
    distillation_id: NotRequired[str]
