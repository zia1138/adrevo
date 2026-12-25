"""Durable layout on the driver filesystem.

    initial.tar.gz                 starter input snapshot
    best.tar.gz                    input snapshot with the best verified /app
    search.json                    race outcomes and current global best
    trials.jsonl                   one metadata record per invocation
    trials/000001-propose.tar.gz
    trials/000002-optimize.tar.gz
    ...

Snapshots supply inputs for future work. Each trials/ tarball preserves a
single Harbor invocation for inspection and replay, including instruction.md,
job.yaml, adrevo_metadata.json and any native jobs/ output. The best field
in search.json links best.tar.gz to its source trial.
"""

import json
from collections.abc import Iterable
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo import snapshot, tarball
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
    adrevo_metadata.json and trials.jsonl. race_history holds one summary per completed
    race in chronological order. For example, to inspect the most recent
    winner's verifier output, follow its ID back to the trial record.

        winner_id = archive.race_history[-1]["winner"]
        if winner_id is not None:
            rewards = archive.trial_history[winner_id].get("rewards")

    The driver keeps the starter and incumbent snapshots in memory. The
    global best lives on disk in best.tar.gz and best_id identifies its trial.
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

        # Workers build their own tasks from these shared input snapshots.
        self.initial = self.save_initial(config.base_task)  # Immutable starter inputs.
        self.incumbent = self.initial  # Inputs for the next race.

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

    def reset_implementation(self) -> None:
        """Restore starter code with the latest knowledge, leaving the best untouched."""
        with TemporaryDirectory() as directory:
            knowledge = Path(directory)
            snapshot.extract_knowledge(self.incumbent, Path("environment/app"), knowledge)
            self.incumbent = snapshot.with_knowledge(self.initial, knowledge)
        # No optimization trial has scored this fresh starting point yet.
        self.incumbent_id = None

    def record_race(self, result: RaceSummary) -> None:
        """Include this decision in history before any distillation or restart."""
        self.race_history.append(result)

    def replace_knowledge(self, trial_id: str) -> None:
        """Install a distiller's output without changing the scored parent or best."""
        record = self.trial_history[trial_id]
        if record["kind"] != "distill" or (record.get("rewards") or {}).get("reward") != 1:
            raise ValueError(f"Unverified distillation: {trial_id}")

        # Validate the required index before replacing any knowledge. Only
        # designated paths can cross from the output directory into the task.
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            tarball.extract_artifact(self.load_trial(trial_id), "/app/output", output)
            index = output / "AGENTS.md"
            if not index.is_file() or not index.read_text().strip():
                raise ValueError(f"Missing or blank AGENTS.md in {trial_id}")
            self.incumbent = snapshot.with_knowledge(self.incumbent, output)
        self.race_history[-1]["distillation_id"] = trial_id

    def promote(self, trial_id: str) -> None:
        """Adopt the winner, retaining the previous guide if the worker omitted it."""
        score = self.trial_history[trial_id]["score"]
        if score is None:
            raise ValueError(f"Cannot promote unscored trial {trial_id}")

        self.incumbent = snapshot.winning_snapshot(self.incumbent, self.load_trial(trial_id))
        self.incumbent_id = trial_id
        best_score = self.best_score
        if best_score is None or score > best_score:
            write_bytes(self.root / "best.tar.gz", self.incumbent)
            self.best_id = trial_id

    def create_metadata(
        self, kind: TrialKind, job_yaml_path: Path, tier: Tier | None = None,
        worker_id: int = 0, round_number: int | None = None,
    ) -> TrialMetadata:
        """Allocate a new trial ID and create the trial record before submission.

        id is the Adrevo trial ID and filename stem, e.g. "000042-optimize".
        Harbor's own UUID is recorded separately as harbor_trial_id when available.
        kind is propose, negotiate, portfolio, optimize or distill. job_yaml_name
        names the YAML file and coordination records the run-wide policy.
        worker_id is the zero-based slot. round_number is the zero-based
        negotiation round or None for other kinds.

        Race trials also carry a one-based race number,
        the tier name, and the incumbent's parent_id and parent_score. Both
        parent fields are None on a fresh start.

        The optimizer records its strategy and the trial that supplied it (strategy_id).
        Distillation records the selected race numbers in races.
        The worker adds the Harbor result fields before packaging.
        """
        record: TrialMetadata = {
            "id": f"{next(self.sequence):06d}-{kind}", "kind": kind,
            "job_yaml_name": job_yaml_path.name, "coordination": self.config.coordination,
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
        """Return the archived trial, including its original inputs and collected output."""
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
        """Freeze the starter inputs once. Only the driver needs the project files."""
        destination = self.root / "initial.tar.gz"
        data = snapshot.initial_snapshot(base_task)
        write_bytes(destination, data)
        return data
