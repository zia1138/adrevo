"""One race waits on small score records before transferring the paired tarballs."""

from time import monotonic

import ray
from loguru import logger

from adrevo import parallel
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.planner import plan
from adrevo.optimizer import run_optimizer
from adrevo.records import RaceSummary, JobMetadata


def improves(score: float | None, incumbent: float | None) -> bool:
    """Accept the first valid score and every strictly higher score thereafter."""
    return score is not None and (incumbent is None or score > incumbent)


def race(archive: Archive, tier: Tier) -> RaceSummary:
    """Archive the jobs and return their outcome for the search policy to record."""
    # 1. Plan before starting the optimization clock. Each worker gets a
    # hypothesis to explore and can change direction during its own job.
    planner_id, strategies = plan(archive, tier)

    # 2. Launch independent Harbor jobs from the same checkpoint so one
    # worker's edits cannot change another worker's starting conditions.
    # Every optimizer polls this same actor while its Harbor subprocess runs.
    stop_signal = parallel.StopSignal.remote()
    jobs = []
    try:
        jobs_and_strategies = zip(tier.job_yaml_paths(), strategies, strict=True)
        for slot, (job_yaml_path, strategy) in enumerate(jobs_and_strategies):
            metadata = archive.create_metadata("optimizer", job_yaml_path, tier, slot)
            metadata["planner_id"] = planner_id
            job = run_optimizer.remote(
                archive.incumbent,
                job_yaml=job_yaml_path.read_bytes(),
                metadata=metadata,
                strategy=strategy,
                stop_signal=stop_signal,
            )
            jobs.append(job)
            logger.info("{} | submitted slot {} with {}", metadata["id"], slot, job_yaml_path.name)

        # 3. Limit compute spent after a useful result arrives. first_win
        # stops immediately, grace allows a short competition for a better
        # result, and finish keeps the original deadline.
        logger.info(
            "Waiting for {} optimizers | deadline in {}s | stop policy {}",
            len(jobs), tier.race_seconds, tier.stop_policy,
        )
        reason = wait_for_race_end(jobs, tier, archive.incumbent_score)
        logger.info("Optimizer monitoring ended | {}", reason)
    except KeyboardInterrupt:
        logger.info("Interrupt received during race | stopping outstanding optimizers")
        raise
    finally:
        # Once monitoring ends (including grace expiry or Ctrl-C), set the
        # shared flag. Each worker shuts down its own Harbor subprocess.
        try:
            logger.info("Sending the race stop signal through Ray")
            parallel.request_stop(stop_signal)
        finally:
            # Collect even after a partial launch or an interrupted stop request.
            logger.info("Waiting for optimizer cleanup and collecting {} jobs", len(jobs))
            completed = archive.save_jobs(parallel.collect_jobs(jobs, stop_signal))
            logger.info("Finished collecting {} optimizer jobs", len(completed))

    # 4. Rank all verified, reusable submissions after teardown. The first
    # improvement may have triggered cancellation while a better job was
    # finishing. Submission order breaks ties independently of Ray timing.
    winner = select_winner(completed)
    score = winner["score"] if winner is not None else None

    return {
        "number": len(archive.race_history) + 1, "tier": tier.name,
        "planner_id": planner_id, "optimizer_ids": [job["id"] for job in completed],
        "incumbent_score": archive.incumbent_score,
        "winner": winner["id"] if winner is not None else None, "score": score,
        "improved": improves(score, archive.incumbent_score),
        "stop_reason": reason, "stop_policy": tier.stop_policy,
        "race_seconds": tier.race_seconds, "grace_seconds": tier.grace_seconds,
    }


def wait_for_race_end(jobs: list, tier: Tier, incumbent_score: float | None) -> str:
    """Return the reason to stop monitoring. race() then signals the workers.

    The first improvement can shorten the deadline. Later improvements never
    extend it. The driver selects the winner after collecting all results.
    """
    pending = [metadata_ref for _, metadata_ref in jobs]
    deadline = monotonic() + tier.race_seconds
    reason = "deadline"
    while pending:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return reason
        # Return to Python regularly for Ctrl-C. Only the deadline ends the race on timeout.
        ready, pending = ray.wait(pending, num_returns=1, timeout=min(remaining, 0.2))
        if not ready:
            continue
        metadata: JobMetadata = ray.get(ready[0])
        logger.info(
            "{} | {} | score {} | {} pending",
            metadata["id"], metadata.get("status"), metadata["score"], len(pending),
        )
        if reason != "grace" and improves(metadata["score"], incumbent_score):
            if tier.stop_policy == "first_win":
                return "first_win"
            if tier.stop_policy == "grace":
                grace_end = monotonic() + tier.grace_seconds
                if grace_end < deadline:
                    deadline = grace_end
                    reason = "grace"
                    logger.info(
                        "{} improved the incumbent | grace period {}s",
                        metadata["id"], tier.grace_seconds,
                    )
    return "all_finished"


def select_winner(jobs: list[JobMetadata]) -> JobMetadata | None:
    """Choose the best scored job, keeping the earliest submission on a tie.

    A race can have a winner even if it failed to improve the incumbent.
    Only the search policy decides whether to promote that winner.
    """
    winner = None
    best_score = None
    for job in jobs:
        if improves(job["score"], best_score):
            winner = job
            best_score = job["score"]
    return winner
