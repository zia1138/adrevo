"""Durable layout on the driver filesystem.

    initial.tar.gz                 original task with a nop job
    best.tar.gz                    same task with the best verified /app
    search.json                    race outcomes and current global best
    experiments.jsonl              one metadata record per invocation
    experiments/000001-propose.tar.gz
    experiments/000002-optimize.tar.gz
    ...

Every experiment extracts directly to a Harbor task. Its root also contains
job.yaml, metadata.json and the native jobs/ output. Only the original task
supplies the verifier and build instructions for subsequent races.
"""

import json
from itertools import count
from pathlib import Path

from adrevo.config import AdrevoConfig, Tier
from adrevo.experiment import initial_snapshot, read_file, winning_snapshot, with_agents_md, write_json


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

    experiments maps each Adrevo ID to the trial metadata also stored in
    metadata.json and experiments.jsonl. races holds one summary per completed
    race in chronological order. For example, to inspect the most recent
    winner's verifier output, follow its ID back to the trial record.

        winner_id = archive.races[-1]["winner"]
        if winner_id is not None:
            rewards = archive.experiments[winner_id]["rewards"]

    The starter, incumbent and global best are standalone task snapshots.
    Complete trials, including distillations, stay in experiments/ on disk.
    """

    def __init__(self, config: AdrevoConfig):
        self.config = config  # Resolved search settings for this run.
        self.root = config.archive  # Driver directory for all run outputs.
        self.root.mkdir(parents=True)
        (self.root / "experiments").mkdir()

        self.sequence = count(1)  # Next experiment number in submission order.
        self.experiments: dict[str, dict] = {}  # Experiment ID to trial metadata.
        self.races: list[dict] = []  # Completed race summaries across all tiers.
        self.recent: dict | None = None  # Last race since restart, even across tier changes.

        # Each worker receives one ready-to-use benchmark snapshot.
        self.initial = self.save_initial(config.base_task)  # Immutable starter task.
        self.incumbent = self.initial  # Active task, even before the first valid score.
        self.best: bytes | None = None  # Exact snapshot published as best.tar.gz.

        # Keys into experiments for the active trials.
        self.incumbent_id: str | None = None  # Parent for the next race.
        self.best_id: str | None = None  # Source trial for best.tar.gz.

    @property
    def incumbent_score(self) -> float | None:
        """Score the next race must improve on to advance this tier."""
        return self.experiments[self.incumbent_id]["score"] if self.incumbent_id else None

    @property
    def best_score(self) -> float | None:
        """Highest verified score in the run, or None before the first valid trial."""
        return self.experiments[self.best_id]["score"] if self.best_id else None

    def starter_snapshot(self) -> bytes:
        """Keep only the active AGENTS.md when returning to starter code."""
        if self.incumbent is self.initial:
            return self.initial
        contents = read_file(self.incumbent, "environment/app/AGENTS.md")
        return with_agents_md(self.initial, contents)

    def reset_implementation(self) -> None:
        """Start from unscored starter code while retaining the global best."""
        self.incumbent = self.starter_snapshot()
        self.incumbent_id = None
        self.recent = None

    def promote(self, winner: dict, *, new_best: bool) -> None:
        """Build the next task once on the driver, before any worker sees it."""
        trial_id = winner["id"]
        self.incumbent = winning_snapshot(self.initial, self.load(trial_id), winner)
        self.incumbent_id = trial_id
        if new_best:
            self.best = self.incumbent
            self.best_id = trial_id
            write_bytes(self.root / "best.tar.gz", self.best)

    def metadata(
        self, kind: str, template: Path, tier: Tier | None = None,
        slot: int = 0, round_no: int | None = None,
    ) -> dict:
        """Build the part of a trial record known before the worker starts.

        id is the archive filename without .tar.gz, e.g. "000042-optimize".
        kind is propose, negotiate, portfolio, optimize or distill. job_template
        names the YAML file and coordination records the run-wide policy.
        worker is the zero-based slot within a batch. round is the zero-based
        negotiation round or None for other kinds.

        Race trials also carry a one-based race number,
        the tier name, and the incumbent's parent_id and parent_score. Both
        parent fields are None on a fresh start.

        The optimizer adds strategy_id to link its proposal or portfolio.
        Distillation spans multiple races and adds their numbers as races.
        harbor.execute fills in the result fields on the worker.
        """
        record = {
            "id": f"{next(self.sequence):06d}-{kind}", "kind": kind,
            "job_template": template.name, "coordination": self.config.coordination,
            "worker": slot, "round": round_no,
        }
        if tier is not None:
            record.update(
                tier=tier.name, race=len(self.races) + 1,
                parent_id=self.incumbent_id, parent_score=self.incumbent_score,
            )
        return record

    def path(self, experiment_id: str) -> Path:
        return self.root / "experiments" / f"{experiment_id}.tar.gz"

    def load(self, experiment_id: str) -> bytes:
        return self.path(experiment_id).read_bytes()

    def save(self, data: bytes, metadata: dict) -> None:
        """Write the returned bytes unchanged. Retain only the separate metadata."""
        write_bytes(self.path(metadata["id"]), data)
        self.experiments[metadata["id"]] = metadata

    def index(self, records: list[dict]) -> None:
        """Keep the JSONL index and tie-breaking order independent of worker speed."""
        records.sort(key=lambda record: record["worker"])
        with (self.root / "experiments.jsonl").open("a") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")

    def save_summary(self) -> None:
        """Write search.json with race summaries and optional experiment IDs.

        best identifies the highest scoring optimization across all tiers.
        Each race that triggered distillation records its distillation_id.
        """
        write_json(self.root / "search.json", {
            "best": self.best_id, "best_score": self.best_score,
            "incumbent": self.incumbent_id,
            "races": self.races,
        })

    def save_initial(self, base_task: Path) -> bytes:
        """Freeze the starter task once. Only the driver needs the project files."""
        destination = self.root / "initial.tar.gz"
        data = initial_snapshot(base_task)
        write_bytes(destination, data)
        return data
