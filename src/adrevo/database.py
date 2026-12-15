"""Track the search tree and decide which program workers should try next.

Follow one generation through ProgramDatabase. The worker calls
claim_next_parent once, then pairs acquire_job with complete_trial for
each job it tries. Only "escalate" keeps the claim open for another trial.

Workers can run Harbor in parallel. Ray processes the database calls one
at a time, so each result is compared against the latest search state.
"""

import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from uuid import uuid4

import ray

from adrevo.config import AdrevoConfig


@dataclass
class Program:
    """One verified version of the whole task, stored as <id>.zip.

    Follow parent_id back to the seed or children_ids to all scored variants,
    including ties and regressions. Follow trial_id to see how this version
    was produced. A generation can produce several siblings during escalation.
    """

    generation: int
    parent_id: str | None
    score: float
    job_file: str
    job_rank: int
    agent: str
    model_id: str
    trial_id: str
    runtime_sec: float  # Worker time from unpacking through collection of the result.
    id: str = field(default_factory=lambda: uuid4().hex)
    timestamp: float = field(default_factory=time.time)  # Unix time at insertion.
    children_ids: list[str] = field(default_factory=list)

    @property
    def filename(self) -> str:
        """Return the path relative to the driver's results directory."""
        return f"{self.id}.zip"


@dataclass
class Claim:
    """One worker's attempt to improve a parent using a single sampled strategy.

    Several workers may claim the same parent. Each gets its own generation
    number and keeps the parent's score and search epoch from the moment
    it claimed the work. The seed has no parent, score target or strategy.
    """

    worker_id: int
    generation: int
    search_epoch: int
    parent_id: str | None
    parent_score: float | None
    strategy: str | None
    claim_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: float = field(default_factory=time.time)
    trial_ids: list[str] = field(default_factory=list)  # In job execution order.
    child_id: str | None = None  # Set only when this claim advances the search.
    outcome: str = "active"
    finished_at: float | None = None


@dataclass
class Trial:
    """One Harbor invocation, recorded as soon as the worker gets a lease.

    Adrevo assigns id before launching Harbor so even a startup failure has
    a record. The worker fills in harbor_id and harbor_name from result.json
    when available. The archive holds the job files for inspection. A valid
    reward and a complete set of artifacts also produce a program_id.
    """

    claim_id: str
    job_file: str
    job_rank: int  # Zero-based position in job_ladder, with -1 reserved for nop.
    agent: str
    model_id: str
    id: str = field(default_factory=lambda: uuid4().hex)
    started_at: float = field(default_factory=time.time)
    runtime_sec: float | None = None
    harbor_id: str | None = None
    harbor_name: str | None = None
    archive: str | None = None
    program_id: str | None = None
    score: float | None = None
    outcome: str = "running"
    error: str | None = None


@ray.remote(num_cpus=0)
class ProgramDatabase:
    """Own task bytes and coordinate parallel workers without a shared filesystem.

    The path from the seed to the global best is the committed lineage.
    Workers can step back along that path and try a different branch.

    For example, suppose higher scores win and the lineage is 5 → 8 → 10.
    Backtracking one step makes 8 the next parent. A child scoring 9 becomes
    the branch best and the next parent, while 10 remains the global best.
    If the branch stalls at 9, the next step back goes from 8 to 5. If it
    reaches 11 instead, the new committed lineage is 5 → 8 → 9 → 11.
    """

    def __init__(self, config: AdrevoConfig, identities: dict[str, tuple[str, str]]):
        """Start with an empty tree. Only the nop trial can establish its root."""
        self.config = config
        self.identities = identities
        # A task ZIP stays available for future parent claims. A trial ZIP
        # can leave memory once the driver saves the logs and workspace history.
        self.programs: dict[str, Program] = {}
        self.archives: dict[str, bytes] = {}
        self.trials: dict[str, Trial] = {}
        self.trial_archives: dict[str, bytes] = {}
        self.active_claims: dict[str, Claim] = {}
        self.finished_claims: dict[str, Claim] = {}

        self.global_best_id: str | None = None  # Winner returned by the driver.
        self.search_focus_id: str | None = None  # Parent for the next claim.
        self.branch_best_id: str | None = None  # Best child on the temporary branch.
        self.backtrack_from_id: str | None = None  # Last stop on the committed path.
        self.search_epoch = 0
        self.attempts = 0
        self.cancelled = False

        # Each queue holds claim IDs. A lease lasts through Harbor teardown.
        self.waiting: dict[str, deque[str]] = defaultdict(deque)
        self.leases: dict[str, set[str]] = defaultdict(set)

    def claim_seed(self) -> Claim:
        """Reserve generation zero exclusively for the nop verifier run."""
        if self.global_best_id is not None or self.active_claims:
            raise RuntimeError("The seed has already been claimed")
        claim = Claim(-1, 0, self.search_epoch, None, None, None)
        self.active_claims[claim.claim_id] = claim
        return claim

    def claim_next_parent(self, worker_id: int) -> tuple[Claim, bytes] | None:
        """Return a claim and matching parent ZIP, or None to stop this worker.

        Charge the shared generation budget here so parallel workers cannot
        oversubscribe it. Escalation reuses this claim. Preemption still costs
        a generation, even if the worker was waiting for its first lease.
        """
        if self.cancelled or self.attempts >= self.config.max_generations:
            return None
        parent = self.programs[self.search_focus_id]
        self.attempts += 1
        claim = Claim(
            worker_id=worker_id,
            generation=self.attempts,
            search_epoch=self.search_epoch,
            parent_id=parent.id,
            parent_score=parent.score,
            strategy=self.config.sample_strategy(),
        )
        self.active_claims[claim.claim_id] = claim
        return claim, self.archives[parent.id]

    def should_preempt_claim(self, claim_id: str) -> bool:
        """An ancestor can be revisited, so compare epochs even for equal IDs."""
        claim = self.active_claims.get(claim_id)
        return self.cancelled or claim is None or claim.search_epoch != self.search_epoch

    def acquire_job(self, claim_id: str) -> Trial | None:
        """Give the next job slot to the oldest worker waiting for that YAML file.

        Return None immediately if the claim is stale or the slot is busy.
        The worker checks for preemption before polling again. Waiting inside
        this actor would block the calls that release occupied slots.
        """
        if self.should_preempt_claim(claim_id):
            return None
        claim = self.active_claims[claim_id]
        if claim.trial_ids and self.trials[claim.trial_ids[-1]].outcome == "running":
            raise RuntimeError("Finish the current trial before requesting another lease")
        if claim.parent_id is None:
            # The seed runs the verifier without consuming model capacity.
            trial = Trial(claim_id, self.config.job_ladder[0].job_file, -1, "nop", "nop")
        else:
            # Only granted leases append a trial, so polling keeps the same rank.
            rank = len(claim.trial_ids)
            job = self.config.job_ladder[rank]
            queue = self.waiting[job.job_file]
            holders = self.leases[job.job_file]
            if claim_id not in queue:
                queue.append(claim_id)
            if queue[0] != claim_id or len(holders) >= job.max_concurrent_leases:
                return None
            holders.add(queue.popleft())
            agent, model_id = self.identities[job.job_file]
            trial = Trial(claim_id, job.job_file, rank, agent, model_id)

        self.trials[trial.id] = trial
        claim.trial_ids.append(trial.id)
        return trial

    def _release(self, claim_id: str) -> None:
        """Release an active slot or withdraw a waiter, including on cancellation."""
        for holders in self.leases.values():
            holders.discard(claim_id)
        for queue in self.waiting.values():
            if claim_id in queue:
                queue.remove(claim_id)

    def _store_program(self, claim: Claim, trial: Trial, task_zip: bytes) -> Program:
        """Keep each verified candidate, including ties and intermediate regressions."""
        if trial.score is None or trial.runtime_sec is None:
            raise ValueError("A verified task needs both a score and a runtime")
        program = Program(
            generation=claim.generation,
            parent_id=claim.parent_id,
            score=trial.score,
            job_file=trial.job_file,
            job_rank=trial.job_rank,
            agent=trial.agent,
            model_id=trial.model_id,
            trial_id=trial.id,
            runtime_sec=trial.runtime_sec,
        )
        self.programs[program.id] = program
        self.archives[program.id] = task_zip
        trial.program_id = program.id
        if claim.parent_id is not None:
            self.programs[claim.parent_id].children_ids.append(program.id)
        return program

    def _advance(self, program: Program) -> None:
        """Choose the next parent after the seed or a strict parent improvement.

        Only a global record moves the starting point for backtracking.
        Either kind of improvement supersedes other claims on the old parent.
        """
        best = self.programs.get(self.global_best_id)
        if best is None or self.config.is_better_score(program.score, best.score):
            self.global_best_id = program.id
            self.backtrack_from_id = program.id
            self.branch_best_id = None
        else:
            # Only strict improvements over the current focus reach this point.
            self.branch_best_id = program.id
        self.search_focus_id = program.id
        self.search_epoch += 1

    def _backtrack(self) -> None:
        """Abandon the temporary branch and step up the committed lineage."""
        # Starting from the branch tip could send workers back to the same
        # fork on every failure. Continue from the last committed ancestor.
        ancestor = self.programs[self.backtrack_from_id]
        for _ in range(self.config.backtrack_steps):
            if ancestor.parent_id is None:
                break
            ancestor = self.programs[ancestor.parent_id]

        # Exhaustion at the root should not cancel other workers on that root.
        if self.search_focus_id != ancestor.id:
            self.search_epoch += 1
        self.search_focus_id = ancestor.id
        self.backtrack_from_id = ancestor.id
        self.branch_best_id = None

    def complete_trial(
        self, trial: Trial, task_zip: bytes | None, provenance: bytes
    ) -> str:
        """Store one trial and tell the worker whether to try the next job.

        Compare a live result to its own parent first. If it improves, _advance
        decides whether it also beats the global best. Otherwise the next rank
        gets the same parent. At the final rank, a tie or regression triggers
        backtracking and a missing score leaves the search where it was.
        """
        claim = self.active_claims.get(trial.claim_id)
        # A duplicate submission or late shutdown callback must not add a
        # second child or trigger another backtrack.
        if claim is None or self.trials[trial.id].outcome != "running":
            return self.trials[trial.id].outcome

        trial.archive = f"trials/{trial.id}.zip"
        self.trials[trial.id] = trial
        self.trial_archives[trial.id] = provenance
        # Scoring can finish just before another worker moves the focus. Keep
        # the verified sibling for inspection, but never promote a stale result.
        program = self._store_program(claim, trial, task_zip) if task_zip else None
        if self.should_preempt_claim(claim.claim_id):
            trial.outcome = "cancelled" if self.cancelled else "stale"
        elif program is not None and (
            claim.parent_score is None
            or self.config.is_better_score(program.score, claim.parent_score)
        ):
            self._advance(program)
            claim.child_id = program.id
            trial.outcome = "seed" if claim.parent_id is None else "improved"
        else:
            trial.outcome = "no_improvement" if program else "error"
            if claim.parent_id is not None and trial.job_rank + 1 < len(self.config.job_ladder):
                # Release the current job's slot while keeping the parent claim.
                self._release(claim.claim_id)
                return "escalate"
            # Only a scored failure at the last rank justifies abandoning a branch.
            if program is not None:
                self._backtrack()

        self.finish_claim(claim.claim_id, trial.outcome)
        return trial.outcome

    def finish_claim(self, claim_id: str, outcome: str) -> None:
        """Release the lease and move the claim into history exactly once.

        Both complete_trial and the worker's finally block call this method.
        The first call fixes the outcome. A worker interrupted before reporting
        its result can leave a running trial that also needs to be closed.
        """
        claim = self.active_claims.pop(claim_id, None)
        if claim is None:
            return
        self._release(claim_id)
        claim.outcome = "cancelled" if self.cancelled else outcome
        claim.finished_at = time.time()
        if claim.trial_ids:
            last = self.trials[claim.trial_ids[-1]]
            if last.outcome == "running":
                last.outcome = claim.outcome
                last.runtime_sec = claim.finished_at - last.started_at
        self.finished_claims[claim_id] = claim

    def request_cancellation(self) -> None:
        """Stop granting claims and leases while running workers drain."""
        self.cancelled = True

    def close_abandoned_claims(self) -> None:
        """Release claims left by crashed workers or forced shutdown."""
        for claim_id in list(self.active_claims):
            self.finish_claim(claim_id, "error")

    def best(self) -> Program | None:
        """Return the all-time winner even while exploring a weaker branch."""
        return self.programs.get(self.global_best_id)

    def snapshot(self) -> dict:
        """Capture the metadata for database_state.json in one actor call.

        The driver uses pending_archives as a download list and removes it
        before writing the index. Trials completed after this snapshot wait
        for the next checkpoint.
        """
        best = self.best()
        return {
            "attempts": self.attempts,
            "job_ladder": [asdict(job) for job in self.config.job_ladder],
            "leases": {pool: sorted(ids) for pool, ids in self.leases.items()},
            "best": best.filename if best else None,
            "global_best_id": self.global_best_id,
            "search_focus_id": self.search_focus_id,
            "branch_best_id": self.branch_best_id,
            "backtrack_from_id": self.backtrack_from_id,
            "search_epoch": self.search_epoch,
            "programs": [
                {**asdict(p), "children_count": len(p.children_ids)}
                for p in self.programs.values()
            ],
            "active_claims": {key: asdict(c) for key, c in self.active_claims.items()},
            "finished_claims": {key: asdict(c) for key, c in self.finished_claims.items()},
            "trials": {key: asdict(t) for key, t in self.trials.items()},
            "pending_archives": list(self.trial_archives),
        }

    def get_zip_bytes(self, program_id: str) -> bytes:
        """Fetch the complete Harbor task for a scored program."""
        return self.archives[program_id]

    def get_trial_archive(self, trial_id: str) -> bytes:
        """Fetch a Harbor job archive before the driver acknowledges its download."""
        return self.trial_archives[trial_id]

    def acknowledge_archives(self, trial_ids: list[str]) -> None:
        """Release log bundles only after the driver has persisted them."""
        for trial_id in trial_ids:
            self.trial_archives.pop(trial_id, None)
