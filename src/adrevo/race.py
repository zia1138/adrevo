"""One race waits on small score records before transferring the paired tarballs."""

from time import monotonic

import ray

from adrevo import harbor
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.coordination import coordinate
from adrevo.optimization import run_optimization


def improves(score: float | None, incumbent: float | None) -> bool:
    """Accept the first valid score and every strictly higher score thereafter."""
    return score is not None and (incumbent is None or score > incumbent)


def race(archive: Archive, tier: Tier) -> dict | None:
    """Return the winning trial's full metadata, or None if no score was valid.

    archive.recent_race holds the smaller race summary also appended to archive.race_history.
    Its winner field is a trial ID and score is the winning score. Both
    are None for an unsuccessful race. improved says whether the winner
    established or beat the incumbent.
    """
    # 1. Plan before starting the optimization clock. Each worker gets a
    # hypothesis to explore and can change direction during its own trial.
    strategies = coordinate(archive, tier)

    # 2. Launch independent Harbor trials from the same checkpoint so one
    # worker's edits cannot change another worker's starting conditions.
    stop = harbor.Cancellation.remote()
    trials = []
    try:
        workers = zip(tier.workers(), strategies, strict=True)
        for slot, (template, (text, strategy_id)) in enumerate(workers):
            metadata = archive.create_metadata("optimize", template, tier, slot)
            metadata["strategy_id"] = strategy_id
            trial = run_optimization.remote(
                archive.incumbent,
                settings=harbor.load_template(template),
                metadata=metadata,
                strategy=text,
                score_key=archive.config.score_key,
                valid_key=archive.config.valid_key,
                stop=stop,
            )
            trials.append(trial)

        # 3. Limit compute spent after a useful result arrives. first_win
        # stops immediately, grace allows a short competition for a better
        # result, and finish keeps the original deadline.
        reason = wait_for_winner(trials, tier, archive.incumbent_score)
    finally:
        # Even a partial launch must stop and drain. Signal the optimizers
        # before fetching tarballs so transfers cannot delay cancellation.
        try:
            harbor.cancel_race(stop)
        finally:
            completed = archive.save_trials(harbor.collect_trials(trials))

    # 4. Rank all verified, reusable submissions after teardown. The first
    # improvement may have triggered cancellation while a better trial was
    # finishing. Submission order breaks ties independently of Ray timing.
    valid = (record for record in completed if record["score"] is not None)
    winner = max(valid, key=lambda record: record["score"], default=None)
    score = winner["score"] if winner else None
    # 5. Record the outcome even when no submission qualified. The next
    # planning round sees this race and distillation sees all completed races.
    # stop_reason records what ended the wait under the chosen stop_policy.
    archive.recent_race = {
        "number": len(archive.race_history) + 1, "tier": tier.name,
        "incumbent_score": archive.incumbent_score,
        "winner": winner["id"] if winner else None, "score": score,
        "improved": improves(score, archive.incumbent_score),
        "stop_reason": reason, "stop_policy": tier.stop_policy,
        "race_seconds": tier.race_seconds, "grace_seconds": tier.grace_seconds,
    }
    archive.race_history.append(archive.recent_race)
    return winner


def wait_for_winner(trials: list, tier: Tier, incumbent_score: float | None) -> str:
    """Watch only metadata. The caller handles cancellation, saving and ranking."""
    pending = [metadata_ref for _, metadata_ref in trials]
    deadline = monotonic() + tier.race_seconds
    reason = "deadline"
    while pending:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return reason
        ready, pending = ray.wait(pending, num_returns=1, timeout=remaining)
        if not ready:
            return reason
        metadata = ray.get(ready[0])
        if reason != "grace" and improves(metadata["score"], incumbent_score):
            if tier.stop_policy == "first_win":
                return "first_win"
            if tier.stop_policy == "grace":
                grace_end = monotonic() + tier.grace_seconds
                if grace_end < deadline:
                    deadline = grace_end
                    reason = "grace"
    return "all_finished"
