"""One race waits on small score records before transferring the paired tarballs."""

from time import monotonic

import ray

from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.coordination import coordinate
from adrevo.harbor import Cancellation, finish, save_return
from adrevo.optimization import OptimizationRequest, run_optimization
from adrevo.project import load_template


def improves(score: float | None, incumbent: float | None, tier: Tier) -> bool:
    """Use the same relative threshold for preemption and promotion."""
    if score is None:
        return False
    if incumbent is None:
        return True
    gain = score - incumbent
    return gain > 0 and gain >= tier.min_gain * abs(incumbent)


def race(archive: Archive, tier: Tier) -> dict | None:
    """Run one strategy per slot and return the best valid metadata record."""
    strategies = coordinate(archive, tier)
    stop = Cancellation.remote()
    pending = {}
    completed = []
    try:
        workers = zip(tier.workers(), strategies, strict=True)
        for slot, (template, (text, strategy_id)) in enumerate(workers):
            metadata = archive.metadata("optimize", template, tier, slot)
            metadata["strategy_id"] = strategy_id
            request = OptimizationRequest(
                metadata, load_template(template), text,
                archive.config.score_key, archive.config.valid_key,
            )
            data_ref, meta_ref = run_optimization.remote(
                archive.initial, archive.incumbent or archive.guidance, request, stop,
            )
            pending[meta_ref] = data_ref
        reason = wait_for_winner(archive, tier, pending, completed)
    finally:
        # Signal cancellation before retrieving the triggering worker's bytes.
        # Include verified results which arrived while other workers shut down.
        finish(pending, completed, stop, archive)

    # finish restores submission order so ties are independent of Ray timing.
    valid = (record for record in completed if record["score"] is not None)
    winner = max(valid, key=lambda record: record["score"], default=None)
    score = winner["score"] if winner else None
    archive.recent = {
        "number": len(archive.races) + 1, "campaign": archive.campaign, "tier": tier.name,
        "winner": winner["id"] if winner else None, "score": score,
        "improved": improves(score, archive.incumbent_score, tier), "stop_reason": reason,
        "min_gain": tier.min_gain, "stop_policy": tier.stop_policy,
        "race_seconds": tier.race_seconds, "grace_seconds": tier.grace_seconds,
    }
    archive.races.append(archive.recent)
    return winner


def wait_for_winner(archive: Archive, tier: Tier, pending: dict, completed: list) -> str:
    """Only the first qualifying score can shorten the original race deadline."""
    deadline = monotonic() + tier.race_seconds
    reason = "deadline"
    while pending:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return reason
        ready, _ = ray.wait(list(pending), num_returns=1, timeout=remaining)
        if not ready:
            return reason
        ref = ready[0]
        metadata = ray.get(ref)
        if reason != "grace" and improves(metadata["score"], archive.incumbent_score, tier):
            if tier.stop_policy == "first_win":
                return "first_win"
            if tier.stop_policy == "grace":
                grace_end = monotonic() + tier.grace_seconds
                if grace_end < deadline:
                    deadline = grace_end
                    reason = "grace"

        save_return(pending, ref, metadata, archive)
        completed.append(metadata)
    return "all_finished"
