"""Durable layout on the driver filesystem.

    initial.tar.gz                 original task with a nop job
    best.tar.gz                    same task with the best verified /app
    search.json                    race outcomes and current global best
    trials.jsonl                   one metadata record per invocation
    trials/000001-propose.tar.gz
    trials/000002-optimize.tar.gz
    ...

Every trial tarball extracts directly to a Harbor task. Its root also contains
job.yaml, metadata.json and the native jobs/ output. Only the original task
supplies the verifier and build instructions for subsequent races.
"""

import json
from collections.abc import Iterable
from itertools import count
from pathlib import Path

from adrevo import tarball
from adrevo.config import AdrevoConfig, Tier
from adrevo.records import RaceSummary, TrialKind, TrialMetadata


def write_bytes(path: Path, data: bytes) -> None:
    """Publish complete bytes in a single rename on the driver's filesystem."""
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Archive:
    """Driver-owned search state and persistence. Never send this object to Ray.

    trial_history maps each Adrevo ID to the trial metadata also stored in
    metadata.json and trials.jsonl. race_history holds one summary per completed
    race in chronological order. For example, to inspect the most recent
    winner's verifier output, follow its ID back to the trial record.

        winner_id = archive.race_history[-1]["winner"]
        if winner_id is not None:
            rewards = archive.trial_history[winner_id].get("rewards")

    The starter, incumbent and global best are standalone task snapshots.
    Complete trials, including distillations, stay in trials/ on disk.
    """

    def __init__(self, config: AdrevoConfig):
        self.config = config  # Resolved search settings for this run.
        self.root = config.archive  # Driver directory for all run outputs.
        self.root.mkdir(parents=True)
        (self.root / "trials").mkdir()

        self.sequence = count(1)  # Next trial number in submission order.
        self.trial_history: dict[str, TrialMetadata] = {}  # Adrevo trial ID to trial metadata.
        self.race_history: list[RaceSummary] = []  # Completed race summaries across all tiers.
        self.recent_race: RaceSummary | None = None  # Last race since restart, even across tier changes.

        # Each worker receives one ready-to-use benchmark snapshot.
        self.initial = self.save_initial(config.base_task)  # Immutable starter task.
        self.incumbent = self.initial  # Active task, even before the first valid score.
        self.best: bytes | None = None  # Exact snapshot published as best.tar.gz.

        # Keys into trial_history for the active trials.
        self.incumbent_id: str | None = None  # Parent for the next race.
        self.best_id: str | None = None  # Source trial for best.tar.gz.

    @property
    def incumbent_score(self) -> float | None:
        """Score the next race must improve on to advance this tier."""
        return self.trial_history[self.incumbent_id]["score"] if self.incumbent_id else None

    @property
    def best_score(self) -> float | None:
        """Highest verified score in the run, or None before the first valid trial."""
        return self.trial_history[self.best_id]["score"] if self.best_id else None

    def initial_with_current_agents_md(self) -> bytes:
        """Combine the original code with the incumbent's AGENTS.md.

        If the incumbent deleted AGENTS.md, preserve that deletion too.
        """
        if self.incumbent is self.initial:
            return self.initial
        agents_md = tarball.read_file(self.incumbent, "environment/app/AGENTS.md")
        return tarball.with_agents_md(self.initial, agents_md)

    def reset_implementation(self) -> None:
        """Discard implementation changes while retaining AGENTS.md and the global best."""
        self.incumbent = self.initial_with_current_agents_md()
        # The restarted implementation has no verified score or recent race.
        self.incumbent_id = None
        self.recent_race = None

    def record_race(self, result: RaceSummary) -> None:
        """Keep the same summary for recent planning and full search history."""
        self.race_history.append(result)
        self.recent_race = result

    def update_agents_md(self, text: str, *, trial_id: str) -> None:
        """Install guidance and link its trial to the race that requested it."""
        self.incumbent = tarball.with_agents_md(self.incumbent, text.encode())
        if self.recent_race is not None:
            self.recent_race["distillation_id"] = trial_id

    def promote(self, trial_id: str) -> None:
        """Adopt the winning implementation and publish it if it beats the global best."""
        winner = self.trial_history[trial_id]
        score = winner["score"]
        if score is None:
            raise ValueError(f"Cannot promote unscored trial {trial_id}")

        self.incumbent = tarball.winning_snapshot(self.initial, self.load_trial(trial_id), winner)
        self.incumbent_id = trial_id
        best_score = self.best_score
        if best_score is None or score > best_score:
            self.best = self.incumbent
            self.best_id = trial_id
            write_bytes(self.root / "best.tar.gz", self.best)

    def create_metadata(
        self, kind: TrialKind, template: Path, tier: Tier | None = None,
        worker_id: int = 0, round_number: int | None = None,
    ) -> TrialMetadata:
        """Allocate a new trial ID and create the trial record before submission.

        id is the Adrevo trial ID and filename stem, e.g. "000042-optimize".
        Harbor's own UUID is recorded separately as harbor_trial_id when available.
        kind is propose, negotiate, portfolio, optimize or distill. job_template
        names the YAML file and coordination records the run-wide policy.
        worker_id is the zero-based slot. round_number is the zero-based
        negotiation round or None for other kinds.

        Race trials also carry a one-based race number,
        the tier name, and the incumbent's parent_id and parent_score. Both
        parent fields are None on a fresh start.

        The optimizer adds strategy_id to link its proposal or portfolio.
        Distillation spans multiple races and adds their numbers as races.
        The worker adds the Harbor result fields before packaging.
        """
        record: TrialMetadata = {
            "id": f"{next(self.sequence):06d}-{kind}", "kind": kind,
            "job_template": template.name, "coordination": self.config.coordination,
            "worker_id": worker_id, "round_number": round_number, "score": None,
        }
        if tier is not None:
            record["tier"] = tier.name
            record["race"] = len(self.race_history) + 1
            record["parent_id"] = self.incumbent_id
            record["parent_score"] = self.incumbent_score
        return record

    def trial_path(self, trial_id: str) -> Path:
        return self.root / "trials" / f"{trial_id}.tar.gz"

    def load_trial(self, trial_id: str) -> bytes:
        return self.trial_path(trial_id).read_bytes()

    def save_trial(self, data: bytes, metadata: TrialMetadata) -> None:
        """Write the returned bytes unchanged. Retain only the separate metadata."""
        write_bytes(self.trial_path(metadata["id"]), data)
        self.trial_history[metadata["id"]] = metadata

    def save_trials(
        self, results: Iterable[tuple[bytes, TrialMetadata]],
    ) -> list[TrialMetadata]:
        """Persist plain (tarball, metadata) pairs and return records in input order.

        Keep consuming results after a write failure. If the producer raises,
        the index still includes every trial successfully saved so far.
        """
        completed: list[TrialMetadata] = []
        errors = []
        try:
            for data, metadata in results:
                try:
                    self.save_trial(data, metadata)
                except OSError as exc:
                    errors.append(exc)
                    continue
                completed.append(metadata)
        finally:
            with (self.root / "trials.jsonl").open("a") as stream:
                for record in completed:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")

        if errors:
            raise errors[0]
        return completed

    def save_summary(self) -> None:
        """Write search.json with race summaries and optional trial IDs.

        best identifies the highest scoring optimization across all tiers.
        Each race that triggered distillation records its distillation_id.
        """
        tarball.write_json(self.root / "search.json", {
            "best": self.best_id, "best_score": self.best_score,
            "incumbent": self.incumbent_id,
            "races": self.race_history,
        })

    def save_initial(self, base_task: Path) -> bytes:
        """Freeze the starter task once. Only the driver needs the project files."""
        destination = self.root / "initial.tar.gz"
        data = tarball.initial_snapshot(base_task)
        write_bytes(destination, data)
        return data
