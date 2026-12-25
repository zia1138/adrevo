"""One race waits on small score records before transferring the paired tarballs."""

from time import monotonic

import ray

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
    stop = parallel.Cancellation.remote()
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
                stop=stop,
            )
            jobs.append(job)

        # 3. Limit compute spent after a useful result arrives. first_win
        # stops immediately, grace allows a short competition for a better
        # result, and finish keeps the original deadline.
        reason = wait_for_winner(jobs, tier, archive.incumbent_score)
    finally:
        # Even a partial launch must stop and drain. Signal the optimizers
        # before fetching tarballs so transfers cannot delay cancellation.
        try:
            parallel.cancel_race(stop)
        finally:
            completed = archive.save_jobs(parallel.collect_jobs(jobs))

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


def wait_for_winner(jobs: list, tier: Tier, incumbent_score: float | None) -> str:
    """Watch only metadata. The caller handles cancellation, saving and ranking."""
    pending = [metadata_ref for _, metadata_ref in jobs]
    deadline = monotonic() + tier.race_seconds
    reason = "deadline"
    while pending:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return reason
        ready, pending = ray.wait(pending, num_returns=1, timeout=remaining)
        if not ready:
            return reason
        metadata: JobMetadata = ray.get(ready[0])
        if reason != "grace" and improves(metadata["score"], incumbent_score):
            if tier.stop_policy == "first_win":
                return "first_win"
            if tier.stop_policy == "grace":
                grace_end = monotonic() + tier.grace_seconds
                if grace_end < deadline:
                    deadline = grace_end
                    reason = "grace"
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
