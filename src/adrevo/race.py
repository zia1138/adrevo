"""One coordinated race against a fixed starting implementation."""

from time import monotonic

from adrevo.coordination import Coordinator
from adrevo.harbor import HarborRunner, TrialBatch
from adrevo.models import OptimizationRequest, RaceResult, RaceSpec, Stage, Trial


class Race:
    """Coordinate once, compete in parallel, then rank the archived finishers."""

    def __init__(self, spec: RaceSpec, runner: HarborRunner, coordinator: Coordinator):
        self.spec = spec
        self.runner = runner
        self.coordinator = coordinator
        self.archive = runner.archive

    def run(self) -> RaceResult:
        strategies = self.coordinator.generate(self.spec)
        requests = self.prepare_jobs(strategies)
        with self.runner.start_batch(requests, Stage("optimize", self.spec)) as batch:
            reason = self.run_until_stopped(batch)
        # A better score may arrive during Harbor teardown. Only the archived
        # results are safe to keep as checkpoints for the next race.
        return self.collect_results(batch.trials, reason)

    def prepare_jobs(self, strategies: list[str]) -> list[OptimizationRequest]:
        """Keep assignment order stable for attributing each result to its strategy."""
        return [
            OptimizationRequest(job, strategy, self.spec)
            for job, strategy in zip(self.spec.tier.workers(), strategies, strict=True)
        ]

    def run_until_stopped(self, batch: TrialBatch) -> str:
        """A first win can shorten the deadline exactly once. Later wins never extend it."""
        tier = self.spec.tier
        deadline = monotonic() + tier.race_seconds
        reason = "deadline"
        while batch.pending:
            remaining = deadline - monotonic()
            if remaining <= 0:
                return reason
            trial = batch.next_completed(remaining)
            if trial is None:
                return reason
            if tier.stop_policy == "finish" or reason == "grace":
                continue
            if self.spec.improves(self.runner.candidate(trial)):
                if tier.stop_policy == "first_win":
                    return "first_win"
                grace_end = monotonic() + tier.grace_seconds
                if grace_end < deadline:
                    deadline = grace_end
                    reason = "grace"
        return "all_finished"

    def collect_results(self, trials: list[Trial], reason: str) -> RaceResult:
        """Resolve ties in worker order, independent of Ray completion order."""
        candidates = [self.runner.candidate(trial) for trial in trials]
        winner = max((c for c in candidates if c), key=lambda c: c.score, default=None)
        result = RaceResult(
            number=self.spec.number,
            tier=self.spec.tier.name,
            winner=winner,
            improved=self.spec.improves(winner),
        )
        self.archive.save_outcome(self.spec, result, reason)
        return result
