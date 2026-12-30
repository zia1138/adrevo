"""Durable layout on the driver filesystem.

    initial.tar.gz                 starter input snapshot
    global_best.tar.gz             highest-scoring verified application snapshot
    search.json                    race outcomes and current global best
    jobs/000001-planner.tar.gz
    jobs/000002-optimizer.tar.gz
    ...

Snapshots supply inputs for future work. Each tarball in jobs/ preserves a
single Harbor invocation for inspection and replay, including instruction.md,
job.yaml, adrevo_metadata.json and any native jobs/ output. The global_best field
in search.json links global_best.tar.gz to its source job.
"""

from collections.abc import Iterable
from itertools import count
from pathlib import Path

from loguru import logger

from adrevo import files
from adrevo.config import AdrevoConfig, Tier
from adrevo.records import JobKind, JobMetadata, RaceSummary


def _clear_job_files(app: Path) -> None:
    """Keep transient evidence and deliverables out of every reusable snapshot."""
    for name in files.TRANSIENT_PATHS:
        files.remove(app / name)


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

    How the driver changes the active snapshot:

        Operation               Code        Knowledge          Score
        Initialization          Starter     Starter            Unscored
        promote                 Winner      Unchanged          Winner
        append_knowledge        Unchanged   Prior + findings   Unchanged
        replace_knowledge       Unchanged   Consolidated       Unchanged
        reset_implementation    Starter     Latest             Unscored

    Only promote can update the global best. Saving a job records evidence
    without changing either snapshot. incumbent_id identifies the optimizer
    that earned the current score, even after distillation changes the notes.

    job_history maps each adrevo ID to the job metadata also stored in
    adrevo_metadata.json. race_history holds one summary per completed
    race in chronological order. For example, to inspect the most recent
    winner's verifier output, follow its ID back to the job record.

        winner_id = archive.race_history[-1]["winner"]
        if winner_id is not None:
            rewards = archive.job_history[winner_id].get("rewards")

    The driver keeps the starter and incumbent snapshots in memory. The
    global best lives on disk in global_best.tar.gz and global_best_id identifies its job.
    Complete jobs, including distillations, stay in jobs/ on disk.
    """

    def __init__(self, config: AdrevoConfig):
        self.config = config  # Resolved search settings for this run.
        self.root = config.archive  # Driver directory for all run outputs.
        self.root.mkdir(parents=True)
        (self.root / "jobs").mkdir()

        self.sequence = count(1)  # Next job number in submission order.
        self.job_history: dict[str, JobMetadata] = {}  # adrevo job ID to job metadata.
        self.race_history: list[RaceSummary] = []  # Completed race summaries across all tiers.

        # Workers build their own tasks from these shared input snapshots.
        self.initial_snapshot = self.save_initial(config.task)  # Immutable starter inputs.
        self.incumbent_snapshot = self.initial_snapshot  # Inputs for the next race.

        # Keys into job_history for the active jobs.
        self.incumbent_id: str | None = None  # Job that scored the active code, if any.
        self.global_best_id: str | None = None  # Source job for global_best.tar.gz.

    @property
    def next_race_number(self) -> int:
        """Planning and optimization share this number until search records the race."""
        return len(self.race_history) + 1

    @property
    def incumbent_score(self) -> float | None:
        """Score to beat for progress in the next race, or None after a restart."""
        return self.job_history[self.incumbent_id]["score"] if self.incumbent_id else None

    @property
    def global_best_score(self) -> float | None:
        """Highest verified score in the run, or None before the first valid job."""
        return self.job_history[self.global_best_id]["score"] if self.global_best_id else None

    # Reusable task snapshots

    def save_initial(self, task: Path) -> bytes:
        """Copy the project's reusable inputs into the root of initial.tar.gz.

        The project can also contain config.py, job YAMLs, instruction.md and
        previous runs. The snapshot keeps only the following paths:

            task.toml
            environment/Dockerfile
            environment/app/       starter files without transient job files
            tests/                 original benchmark verifier
            solution/              when present

        The full environment/ tree is copied, including other Docker build inputs.
        Cleanup runs on the temporary copy and leaves the project untouched.
        """
        with files.temp_dir(prefix="adrevo-initial-") as root:
            files.copy(
                source=task,
                source_dir=Path("."),
                destination=root,
                include=("task.toml", "environment", "tests", "solution"),
            )
            _clear_job_files(root / "environment/app")
            snapshot = files.pack(root)
        write_bytes(self.root / "initial.tar.gz", snapshot)
        return snapshot

    def promote(self, job_id: str) -> None:
        """Promote the winner's collected app into the next task's environment.

        The first copy restores the incumbent snapshot, including its original
        Dockerfile and tests. The second copy replaces only environment/app/.
        For example, the winning implementation moves between these paths:

            Winning job    jobs/<job>/<trial>/artifacts/app/main.py
            New snapshot   environment/app/main.py

        The archived job retains its original inputs, which may have no main.py
        when the optimizer created the implementation from scratch.
        """
        metadata = self.job_history[job_id]
        score = metadata["score"]
        if score is None:
            raise ValueError(f"Cannot promote unscored job {job_id}")

        logger.info("{} | promoting verified implementation with score {}", job_id, score)
        with files.temp_dir(prefix="adrevo-promote-") as root:
            files.copy(source=self.incumbent_snapshot, source_dir=Path("."), destination=root)
            app = root / "environment/app"
            # Promotion selects code. Only distillation can change accumulated knowledge.
            preserved = (*files.INSTRUCTION_PATHS, *files.KNOWLEDGE_PATHS)
            prior = {
                name: (app / name).read_bytes() for name in preserved if (app / name).is_file()
            }

            # Replace the whole app so files deleted by the optimizer stay deleted.
            files.remove(app)
            files.copy(
                source=self.job_path(job_id),
                source_dir=files.trial_artifacts(metadata) / "app",
                destination=app,
            )
            _clear_job_files(app)
            if not any(app.iterdir()):
                raise ValueError(f"Missing /app artifacts in {metadata['id']}")

            # Restore the exact inputs, including the absence of optional knowledge.
            for name in preserved:
                files.remove(app / name)
                if name in prior:
                    (app / name).write_bytes(prior[name])
            self.incumbent_snapshot = files.pack(root)

        self.incumbent_id = job_id
        global_best_score = self.global_best_score
        if global_best_score is None or score > global_best_score:
            write_bytes(self.root / "global_best.tar.gz", self.incumbent_snapshot)
            self.global_best_id = job_id
            logger.info("{} | saved new global best {} to global_best.tar.gz", job_id, score)

    def reset_implementation(self) -> None:
        """Restore the original task files and carry forward the latest knowledge.

        Both snapshots store knowledge under environment/app/. Clear starter
        notes first so files absent from the incumbent stay absent.
        """
        with files.temp_dir(prefix="adrevo-reset-") as root:
            files.copy(source=self.initial_snapshot, source_dir=Path("."), destination=root)
            app = root / "environment/app"
            for name in files.KNOWLEDGE_PATHS:
                files.remove(app / name)
            files.copy(
                source=self.incumbent_snapshot,
                source_dir=Path("environment/app"),
                destination=app,
                include=files.KNOWLEDGE_PATHS,
            )
            self.incumbent_snapshot = files.pack(root)
        self.incumbent_id = None

    def append_knowledge(self, findings: str) -> None:
        """Keep all prior notes and append the latest race's findings once."""
        self._write_knowledge(findings, append=True)

    def replace_knowledge(self, knowledge: str) -> None:
        """Install a complete document distilled from all completed races."""
        self._write_knowledge(knowledge, append=False)

    def _write_knowledge(self, text: str, *, append: bool) -> None:
        """Update only the next race's notes, leaving scores and archived jobs intact."""
        with files.temp_dir(prefix="adrevo-knowledge-") as root:
            files.copy(source=self.incumbent_snapshot, source_dir=Path("."), destination=root)
            path = root / "environment/app/KNOWLEDGE.md"
            contents = text.encode("utf-8")
            if append and path.is_file():
                # Preserve the existing bytes and separate Markdown blocks by a blank line.
                prior = path.read_bytes()
                if prior:
                    trailing = len(prior) - len(prior.rstrip(b"\n"))
                    separator = b"\n" * max(0, 2 - trailing)
                    contents = prior + separator + contents.lstrip(b"\r\n")
            files.remove(path)
            path.write_bytes(contents)
            self.incumbent_snapshot = files.pack(root)

    # Archived Harbor jobs

    def create_metadata(
        self, kind: JobKind, job_yaml_path: Path, tier: Tier | None = None,
        worker_id: int | None = None, *, attempt: int = 1,
    ) -> JobMetadata:
        """Allocate a new job ID and create the job record before submission.

        The driver chooses metadata["id"] for jobs/<id>.tar.gz. Inside that
        archive Harbor has its own jobs/<job>/<trial>/ tree. The Ray worker
        discovers those paths and the trial UUID only after running Harbor.
        save_job() registers the completed record returned by the worker.

        Each planner and its optimizers share the same starting and global best scores.
        Only optimizers have a worker slot. Distillation runs after the race
        is recorded and identifies the races in its history explicitly.
        """
        record: JobMetadata = {
            "id": f"{next(self.sequence):06d}-{kind}", "kind": kind,
            "job_yaml_name": job_yaml_path.name, "score": None,
            "attempt": attempt, "trial_artifacts": None,
        }
        if worker_id is not None:
            record["worker_id"] = worker_id
        if tier is not None:
            record["tier"] = tier.name
            record["race"] = self.next_race_number
            record["parent_id"] = self.incumbent_id
            record["parent_score"] = self.incumbent_score
            record["global_best_score"] = self.global_best_score
        return record

    def job_path(self, job_id: str) -> Path:
        return self.root / "jobs" / f"{job_id}.tar.gz"

    def save_job(self, job_tar: bytes, metadata: JobMetadata) -> None:
        """Save the packed task and index the worker's returned metadata by adrevo ID.

        The same record is already inside the tarball as adrevo_metadata.json.
        Its Harbor paths are relative to the tarball root, so reading a trial's
        artifacts starts inside this job, not in the driver's jobs/ directory.
        """
        write_bytes(self.job_path(metadata["id"]), job_tar)
        self.job_history[metadata["id"]] = metadata
        logger.info(
            "{} | archived {:.2f} MiB | {} | model {} | reward {} | score {}",
            metadata["id"], len(job_tar) / (1024 * 1024), metadata.get("status"),
            metadata.get("model"), (metadata.get("rewards") or {}).get("reward"), metadata["score"],
        )

    def save_jobs(
        self, results: Iterable[tuple[bytes, JobMetadata]],
    ) -> list[JobMetadata]:
        """Persist plain (tarball, metadata) pairs and return records in input order.

        Keep saving other jobs after a write failure, then report the first error.
        """
        completed: list[JobMetadata] = []
        first_error = None
        for job_tar, metadata in results:
            try:
                self.save_job(job_tar, metadata)
            except OSError as exc:
                if first_error is None:
                    first_error = exc
                continue
            completed.append(metadata)

        if first_error is not None:
            raise first_error
        return completed

    # Race history and search summary

    def save_summary(self) -> None:
        """Write search.json with race summaries and optional job IDs.

        global_best identifies the highest-scoring job across all tiers and restarts.
        incumbent identifies the current implementation and clears on restart.
        Each race that triggered distillation records its distillation_id.
        """
        files.write_json(self.root / "search.json", {
            "global_best": self.global_best_id,
            "global_best_score": self.global_best_score,
            "incumbent": self.incumbent_id,
            "incumbent_score": self.incumbent_score,
            "races": self.race_history,
        })
