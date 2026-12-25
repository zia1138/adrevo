"""Durable layout on the driver filesystem.

    initial.tar.gz                 starter input snapshot
    best.tar.gz                    input snapshot with the best verified /app
    search.json                    race outcomes and current global best
    jobs.jsonl                     one metadata record per invocation
    jobs/000001-planner.tar.gz
    jobs/000002-optimizer.tar.gz
    ...

Snapshots supply inputs for future work. Each tarball in jobs/ preserves a
single Harbor invocation for inspection and replay, including instruction.md,
job.yaml, adrevo_metadata.json and any native jobs/ output. The best field
in search.json links best.tar.gz to its source job.
"""

import json
from collections.abc import Iterable
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo import files, snapshot
from adrevo.config import AdrevoConfig, Tier
from adrevo.records import JobKind, JobMetadata, RaceSummary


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

    job_history maps each Adrevo ID to the job metadata also stored in
    adrevo_metadata.json and jobs.jsonl. race_history holds one summary per completed
    race in chronological order. For example, to inspect the most recent
    winner's verifier output, follow its ID back to the job record.

        winner_id = archive.race_history[-1]["winner"]
        if winner_id is not None:
            rewards = archive.job_history[winner_id].get("rewards")

    The driver keeps the starter and incumbent snapshots in memory. The
    global best lives on disk in best.tar.gz and best_id identifies its job.
    Complete jobs, including distillations, stay in jobs/ on disk.
    """

    def __init__(self, config: AdrevoConfig):
        self.config = config  # Resolved search settings for this run.
        self.root = config.archive  # Driver directory for all run outputs.
        self.root.mkdir(parents=True)
        (self.root / "jobs").mkdir()

        self.sequence = count(1)  # Next job number in submission order.
        self.job_history: dict[str, JobMetadata] = {}  # Adrevo job ID to job metadata.
        self.race_history: list[RaceSummary] = []  # Completed race summaries across all tiers.

        # Workers build their own tasks from these shared input snapshots.
        self.initial = self.save_initial(config.task)  # Immutable starter inputs.
        self.incumbent = self.initial  # Inputs for the next race.

        # Keys into job_history for the active jobs.
        self.incumbent_id: str | None = None  # Parent for the next race.
        self.best_id: str | None = None  # Source job for best.tar.gz.

    @property
    def incumbent_score(self) -> float | None:
        """Score the next race must improve on to advance this tier."""
        return self.job_history[self.incumbent_id]["score"] if self.incumbent_id else None

    @property
    def best_score(self) -> float | None:
        """Highest verified score in the run, or None before the first valid job."""
        return self.job_history[self.best_id]["score"] if self.best_id else None

    def reset_implementation(self) -> None:
        """Carry the latest knowledge into a fresh copy of the starter code.

        Incumbent environment/app/AGENTS.md -> <temp>/AGENTS.md
        <temp>/AGENTS.md -> new incumbent environment/app/AGENTS.md

        The second copy starts from self.initial. This preserves the latest
        guide even if distillation changed it after the last scored job.
        """
        with TemporaryDirectory() as directory:
            knowledge = Path(directory)
            files.copy(
                source=self.incumbent,
                source_dir=files.TASK_ENVIRONMENT / "app",
                destination=knowledge,
                include=snapshot.KNOWLEDGE_PATHS,
            )
            self.incumbent = snapshot.with_knowledge(self.initial, knowledge)
        # No optimization job has scored this fresh starting point yet.
        self.incumbent_id = None

    def record_race(self, result: RaceSummary) -> None:
        """Include this decision in history before any distillation or restart."""
        self.race_history.append(result)

    def replace_knowledge(self, job_id: str) -> None:
        """Install the distiller's deliverable while retaining the scored code.

        Within the archived job, artifacts/app/AGENTS.md is the collected
        project guide. The requested replacement is one directory deeper:

            artifacts/app/output/AGENTS.md -> <temp>/output/AGENTS.md
            <temp>/output/AGENTS.md -> incumbent environment/app/AGENTS.md

        Validate the temporary copy before building the new snapshot.
        """
        record = self.job_history[job_id]
        if record["kind"] != "distiller" or (record.get("rewards") or {}).get("reward") != 1:
            raise ValueError(f"Unverified distillation: {job_id}")

        # Validate the required index before replacing any knowledge. Only
        # designated paths can cross from the output directory into the task.
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            files.copy(
                source=self.job_path(job_id),
                source_dir=files.trial_artifacts(record) / "app/output",
                destination=output,
                include=snapshot.KNOWLEDGE_PATHS,
            )
            index = output / "AGENTS.md"
            if not index.is_file() or not index.read_text().strip():
                raise ValueError(f"Missing or blank AGENTS.md in {job_id}")
            self.incumbent = snapshot.with_knowledge(self.incumbent, output)
        self.race_history[-1]["distillation_id"] = job_id

    def promote(self, job_id: str) -> None:
        """Adopt the winner, retaining the previous guide if the worker omitted it."""
        score = self.job_history[job_id]["score"]
        if score is None:
            raise ValueError(f"Cannot promote unscored job {job_id}")

        self.incumbent = snapshot.winning_snapshot(
            self.incumbent, self.job_path(job_id), self.job_history[job_id],
        )
        self.incumbent_id = job_id
        best_score = self.best_score
        if best_score is None or score > best_score:
            write_bytes(self.root / "best.tar.gz", self.incumbent)
            self.best_id = job_id

    def create_metadata(
        self, kind: JobKind, job_yaml_path: Path, tier: Tier | None = None,
        worker_id: int | None = None,
    ) -> JobMetadata:
        """Allocate a new job ID and create the job record before submission.

        The driver chooses metadata["id"] for jobs/<id>.tar.gz. Inside that
        archive Harbor has its own jobs/<job>/<trial>/ tree. The Ray worker
        discovers those paths and the trial UUID only after running Harbor.
        save_job() registers the completed record returned by the worker.

        Each planner and its optimizers share a race number and scored parent.
        Only optimizers have a worker slot. Distillation runs after the race
        is recorded and identifies the races in its history explicitly.
        """
        record: JobMetadata = {
            "id": f"{next(self.sequence):06d}-{kind}", "kind": kind,
            "job_yaml_name": job_yaml_path.name, "score": None,
            "task_environment": str(files.TASK_ENVIRONMENT), "trial_artifacts": None,
        }
        if worker_id is not None:
            record["worker_id"] = worker_id
        if tier is not None:
            record["tier"] = tier.name
            record["race"] = len(self.race_history) + 1
            record["parent_id"] = self.incumbent_id
            record["parent_score"] = self.incumbent_score
        return record

    def job_path(self, job_id: str) -> Path:
        return self.root / "jobs" / f"{job_id}.tar.gz"

    def load_job(self, job_id: str) -> bytes:
        """Return the archived job, including its original inputs and collected output."""
        return self.job_path(job_id).read_bytes()

    def save_job(self, data: bytes, metadata: JobMetadata) -> None:
        """Save the packed task and index the worker's returned metadata by Adrevo ID.

        The same record is already inside the tarball as adrevo_metadata.json.
        Its Harbor paths are relative to the tarball root, so reading a trial's
        artifacts starts inside this job, not in the driver's jobs/ directory.
        """
        write_bytes(self.job_path(metadata["id"]), data)
        self.job_history[metadata["id"]] = metadata

    def save_jobs(
        self, results: Iterable[tuple[bytes, JobMetadata]],
    ) -> list[JobMetadata]:
        """Persist plain (tarball, metadata) pairs and return records in input order.

        Keep consuming results after a write failure. If the producer raises,
        the index still includes every job successfully saved so far.
        """
        completed: list[JobMetadata] = []
        errors = []
        try:
            for data, metadata in results:
                try:
                    self.save_job(data, metadata)
                except OSError as exc:
                    errors.append(exc)
                    continue
                completed.append(metadata)
        finally:
            with (self.root / "jobs.jsonl").open("a") as stream:
                for record in completed:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")

        if errors:
            raise errors[0]
        return completed

    def save_summary(self) -> None:
        """Write search.json with race summaries and optional job IDs.

        best identifies the highest scoring optimization across all tiers.
        Each race that triggered distillation records its distillation_id.
        """
        files.write_json(self.root / "search.json", {
            "best": self.best_id, "best_score": self.best_score,
            "incumbent": self.incumbent_id,
            "races": self.race_history,
        })

    def save_initial(self, task: Path) -> bytes:
        """Freeze the starter inputs once. Only the driver needs the project files."""
        destination = self.root / "initial.tar.gz"
        data = snapshot.initial_snapshot(task)
        write_bytes(destination, data)
        return data
