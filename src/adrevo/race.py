"""Run one race on the driver.

Each Ray worker owns one optimizer slot and its Harbor subprocess. The
driver watches metadata, signals the workers to stop and archives their
tarballs. search() uses the resulting RaceSummary to choose the next tier.
"""

from operator import itemgetter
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
        assignments = zip(tier.job_yaml_paths(), strategies, strict=True)
        for slot, (path, strategy) in enumerate(assignments):
            metadata = archive.create_metadata("optimizer", path, tier, slot)
            metadata["planner_id"] = planner_id
            job = run_optimizer.remote(
                archive.incumbent_snapshot,
                job_yaml=path.read_bytes(),
                metadata=metadata,
                strategy=strategy,
                stop_signal=stop_signal,
                max_attempts=archive.config.optimizer_attempts,
            )
            jobs.append(job)
            logger.info("{} | submitted slot {} with {}", metadata["id"], slot, path.name)

        # 3. Limit compute spent after a useful result arrives. first_win
        # stops immediately, grace allows a short competition for a better
        # result, and finish keeps the original deadline.
        logger.info(
            "Waiting for {} optimizers | deadline in {}s | stop policy {}",
            len(jobs), tier.race_seconds, tier.stop_policy,
        )
        reason = wait_for_race_end(jobs, tier, archive.incumbent_score)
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
            results = parallel.collect_jobs(jobs, stop_signal)
            completed = archive.save_jobs(results)
            logger.info("Finished collecting {} optimizer jobs", len(completed))

    # 4. Rank all verified, reusable submissions after teardown. The first
    # improvement may have triggered cancellation while a better job was
    # finishing. Submission order breaks ties independently of Ray timing.
    winner = select_winner(completed)
    score = winner["score"] if winner is not None else None

    # search() adds the transition after deciding whether to promote the winner.
    return {
        "number": archive.next_race_number, "tier": tier.name,
        "planner_id": planner_id, "optimizer_ids": [job["id"] for job in completed],
        "incumbent_score": archive.incumbent_score,
        "winner": winner["id"] if winner is not None else None, "score": score,
        "improved": improves(score, archive.incumbent_score),
        "stop_reason": reason, "stop_policy": tier.stop_policy,
        "race_seconds": tier.race_seconds, "grace_seconds": tier.grace_seconds,
    }


def wait_for_race_end(jobs: list, tier: Tier, incumbent_score: float | None) -> str:
    """Watch one metadata reference per slot until the race ends.

    The first improvement can shorten the deadline. Later improvements never
    extend it. The driver ranks all results after teardown.
    """
    pending = [metadata_ref for _, metadata_ref in jobs]
    deadline = monotonic() + tier.race_seconds
    reason = "deadline"
    while pending:
        remaining = deadline - monotonic()
        if remaining <= 0:
            logger.info(
                "{} expired | {} of {} optimizer results still pending",
                "Grace period" if reason == "grace" else "Race deadline",
                len(pending), len(jobs),
            )
            return reason
        # Return to Python regularly for Ctrl-C. Only the deadline ends the race on timeout.
        ready, pending = ray.wait(pending, num_returns=1, timeout=min(remaining, 0.2))
        if not ready:
            continue
        metadata: JobMetadata = ray.get(ready[0])
        score = metadata["score"]
        logger.info(
            "{} | {} | {} | score {} | incumbent {} | {} of {} finished",
            metadata["id"], metadata.get("status"), describe_result(metadata, incumbent_score),
            score, incumbent_score, len(jobs) - len(pending), len(jobs),
        )
        # Report decisions only when a result arrives, never on the polling interval.
        if reason != "grace" and improves(score, incumbent_score):
            if tier.stop_policy == "first_win":
                logger.info("first_win | ending race | pending optimizers {}", len(pending))
                return "first_win"
            if pending and tier.stop_policy == "grace":
                grace_end = monotonic() + tier.grace_seconds
                if grace_end < deadline:
                    deadline = grace_end
                    reason = "grace"
                    logger.info("Starting {}s grace period", tier.grace_seconds)
                else:
                    logger.info("Race deadline arrives within the grace period | keeping deadline")
            if pending and tier.stop_policy == "finish":
                logger.info("finish | keeping the original race deadline despite progress")
        if pending:
            logger.info(
                "Continuing to wait | pending optimizers {} | {:.1f}s until {}",
                len(pending), max(0, deadline - monotonic()),
                "grace period ends" if reason == "grace" else "race deadline",
            )
    logger.info("All optimizers finished | total {}", len(jobs))
    return "all_finished"


def describe_result(job: JobMetadata, incumbent_score: float | None) -> str:
    """Explain each result against the same starting score, before winner selection."""
    score = job["score"]
    if score is None:
        if (job.get("rewards") or {}).get("valid") == 0:
            return "failed correctness checks"
        return "no usable score"
    if incumbent_score is None:
        return "valid score with no incumbent"
    if score == incumbent_score:
        return "tied incumbent"
    return "improved on incumbent" if score > incumbent_score else "regressed"


def select_winner(jobs: list[JobMetadata]) -> JobMetadata | None:
    """Choose the highest-scoring job in this race, keeping the earliest submission on a tie.

    A race can have a winner even if it failed to improve the incumbent.
    Only the search policy decides whether to promote that winner.
    """
    scored = (job for job in jobs if job["score"] is not None)
    return max(scored, key=itemgetter("score"), default=None)
