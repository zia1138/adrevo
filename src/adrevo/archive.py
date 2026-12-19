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

from adrevo.config import AdrevoConfig, Tier
from adrevo.tarball import initial_snapshot, read_file, winning_snapshot, with_agents_md, write_json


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
            rewards = archive.trial_history[winner_id]["rewards"]

    The starter, incumbent and global best are standalone task snapshots.
    Complete trials, including distillations, stay in trials/ on disk.
    """

    def __init__(self, config: AdrevoConfig):
        self.config = config  # Resolved search settings for this run.
        self.root = config.archive  # Driver directory for all run outputs.
        self.root.mkdir(parents=True)
        (self.root / "trials").mkdir()

        self.sequence = count(1)  # Next trial number in submission order.
        self.trial_history: dict[str, dict] = {}  # Adrevo trial ID to trial metadata.
        self.race_history: list[dict] = []  # Completed race summaries across all tiers.
        self.recent_race: dict | None = None  # Last race since restart, even across tier changes.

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
        agents_md = read_file(self.incumbent, "environment/app/AGENTS.md")
        return with_agents_md(self.initial, agents_md)

    def reset_implementation(self) -> None:
        """Discard implementation changes while retaining AGENTS.md and the global best."""
        self.incumbent = self.initial_with_current_agents_md()
        # The restarted implementation has no verified score or recent race.
        self.incumbent_id = None
        self.recent_race = None

    def promote(self, winner: dict, *, new_best: bool) -> None:
        """Build the next task once on the driver, before any worker sees it."""
        trial_id = winner["id"]
        self.incumbent = winning_snapshot(self.initial, self.load(trial_id), winner)
        self.incumbent_id = trial_id
        if new_best:
            self.best = self.incumbent
            self.best_id = trial_id
            write_bytes(self.root / "best.tar.gz", self.best)

    def create_metadata(
        self, kind: str, template: Path, tier: Tier | None = None,
        slot: int = 0, round_no: int | None = None,
    ) -> dict:
        """Allocate a new trial ID and create the trial record before submission.

        id is the Adrevo trial ID and filename stem, e.g. "000042-optimize".
        Harbor's own UUID is recorded separately as trial_id when available.
        kind is propose, negotiate, portfolio, optimize or distill. job_template
        names the YAML file and coordination records the run-wide policy.
        worker is the zero-based slot within a batch. round is the zero-based
        negotiation round or None for other kinds.

        Race trials also carry a one-based race number,
        the tier name, and the incumbent's parent_id and parent_score. Both
        parent fields are None on a fresh start.

        The optimizer adds strategy_id to link its proposal or portfolio.
        Distillation spans multiple races and adds their numbers as races.
        The worker adds the Harbor result fields before packaging.
        """
        record = {
            "id": f"{next(self.sequence):06d}-{kind}", "kind": kind,
            "job_template": template.name, "coordination": self.config.coordination,
            "worker": slot, "round": round_no,
        }
        if tier is not None:
            record.update(
                tier=tier.name, race=len(self.race_history) + 1,
                parent_id=self.incumbent_id, parent_score=self.incumbent_score,
            )
        return record

    def path(self, trial_id: str) -> Path:
        return self.root / "trials" / f"{trial_id}.tar.gz"

    def load(self, trial_id: str) -> bytes:
        return self.path(trial_id).read_bytes()

    def save_trial(self, data: bytes, metadata: dict) -> None:
        """Write the returned bytes unchanged. Retain only the separate metadata."""
        write_bytes(self.path(metadata["id"]), data)
        self.trial_history[metadata["id"]] = metadata

    def save_trials(self, results: Iterable[tuple[bytes, dict]]) -> list[dict]:
        """Persist plain (tarball, metadata) pairs and return records in input order.

        Keep consuming results after a write failure. If the producer raises,
        the index still includes every trial successfully saved so far.
        """
        completed = []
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
        write_json(self.root / "search.json", {
            "best": self.best_id, "best_score": self.best_score,
            "incumbent": self.incumbent_id,
            "races": self.race_history,
        })

    def save_initial(self, base_task: Path) -> bytes:
        """Freeze the starter task once. Only the driver needs the project files."""
        destination = self.root / "initial.tar.gz"
        data = initial_snapshot(base_task)
        write_bytes(destination, data)
        return data
