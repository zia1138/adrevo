"""Durable layout on the driver filesystem.

    initial.tar.gz                 starter input snapshot
    best.tar.gz                    input snapshot with the best verified /app
    search.json                    race outcomes and current global best
    jobs/000001-planner.tar.gz
    jobs/000002-optimizer.tar.gz
    ...

Snapshots supply inputs for future work. Each tarball in jobs/ preserves a
single Harbor invocation for inspection and replay, including instruction.md,
job.yaml, adrevo_metadata.json and any native jobs/ output. The best field
in search.json links best.tar.gz to its source job.
"""

from collections.abc import Iterable
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from loguru import logger

from adrevo import files
from adrevo.config import AdrevoConfig, Tier
from adrevo.records import JobKind, JobMetadata, RaceSummary


# These files travel independently of the implementation on restart or distillation.
KNOWLEDGE_PATHS = ("KNOWLEDGE.md",)
# All roles share the same project instructions throughout the search.
INSTRUCTION_PATHS = ("OBJECTIVE.md", "PLANNER.md", "DISTILLER.md")


def _clear_job_files(app: Path) -> None:
    """Keep transient evidence and deliverables out of every reusable snapshot."""
    files.remove(app / "history")
    files.remove(app / "output")


def write_bytes(path: Path, data: bytes) -> None:
    """Publish complete bytes in a single rename on the driver's filesystem."""
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class InvalidDistillation(ValueError):
    """A retryable problem with the distiller's collected output."""


class Archive:
    """Driver-owned search state and persistence. Never send this object to Ray.

    job_history maps each Adrevo ID to the job metadata also stored in
    adrevo_metadata.json. race_history holds one summary per completed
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

    # Reusable task snapshots

    def save_initial(self, task: Path) -> bytes:
        """Copy the project's reusable inputs into the root of initial.tar.gz.

        The project can also contain config.py, job YAMLs, instruction.md and
        previous runs. The snapshot keeps only the following paths:

            task.toml
            environment/Dockerfile
            environment/app/       starter files, excluding history/ and output/
            tests/                 original benchmark verifier
            solution/              when present

        The full environment/ tree is copied, including other Docker build inputs.
        Cleanup runs on the temporary copy and leaves the project untouched.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            files.copy(
                source=task,
                source_dir=Path("."),
                destination=root,
                include=("task.toml", "environment", "tests", "solution"),
            )
            _clear_job_files(root / "environment/app")
            data = files.pack(root)
        write_bytes(self.root / "initial.tar.gz", data)
        return data

    def promote(self, job_id: str) -> None:
        """Promote the winner's collected app into the next task's environment.

        The first copy restores the incumbent snapshot, including its original
        Dockerfile and tests. The second copy replaces only environment/app/.
        For example, the winning implementation moves between these paths:

            Winning job    jobs/<job>/<trial>/artifacts/app/main.py
            New snapshot   environment/app/main.py

        The winning job's own environment/app/main.py is its starting version.
        Both versions remain in the archived job.
        """
        metadata = self.job_history[job_id]
        score = metadata["score"]
        if score is None:
            raise ValueError(f"Cannot promote unscored job {job_id}")

        logger.info("{} | promoting verified implementation with score {}", job_id, score)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            files.copy(source=self.incumbent, source_dir=Path("."), destination=root)
            app = root / "environment/app"
            instructions = {name: (app / name).read_bytes() for name in INSTRUCTION_PATHS}
            knowledge = app / "KNOWLEDGE.md"
            previous_knowledge = knowledge.read_bytes() if knowledge.is_file() else None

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

            # Keep project instructions fixed even if the optimizer changed them.
            for name, contents in instructions.items():
                files.remove(app / name)
                (app / name).write_bytes(contents)

            # A fresh task may have no knowledge yet. A missing or blank submission
            # should never discard findings accumulated in earlier races.
            if not knowledge.is_file() or not knowledge.read_text(errors="ignore").strip():
                files.remove(knowledge)
                if previous_knowledge is not None:
                    knowledge.write_bytes(previous_knowledge)
            self.incumbent = files.pack(root)

        self.incumbent_id = job_id
        best_score = self.best_score
        if best_score is None or score > best_score:
            write_bytes(self.root / "best.tar.gz", self.incumbent)
            self.best_id = job_id
            logger.info("{} | saved new global best {} to best.tar.gz", job_id, score)

    def reset_implementation(self) -> None:
        """Carry the latest knowledge into a fresh copy of the starter code.

        Incumbent environment/app/KNOWLEDGE.md -> <temp>/KNOWLEDGE.md
        <temp>/KNOWLEDGE.md -> new incumbent environment/app/KNOWLEDGE.md

        The second copy starts from self.initial. This preserves the latest
        knowledge even if distillation changed it after the last scored job.
        """
        with TemporaryDirectory() as directory:
            knowledge = Path(directory)
            files.copy(
                source=self.incumbent,
                source_dir=files.TASK_ENVIRONMENT / "app",
                destination=knowledge,
                include=KNOWLEDGE_PATHS,
            )
            self.incumbent = self._with_knowledge(self.initial, knowledge)
        # No optimization job has scored this fresh starting point yet.
        self.incumbent_id = None

    def replace_knowledge(self, job_id: str) -> None:
        """Install the distiller's deliverable while retaining the scored code.

        Within the archived job, artifacts/app/KNOWLEDGE.md holds the agent's copy of
        the prior knowledge, if present. The requested replacement is one directory deeper:

            artifacts/app/output/KNOWLEDGE.md -> <temp>/output/KNOWLEDGE.md
            <temp>/output/KNOWLEDGE.md -> incumbent environment/app/KNOWLEDGE.md

        InvalidDistillation leaves the incumbent and race record untouched.
        """
        record = self.job_history[job_id]
        if record["kind"] != "distiller":
            raise ValueError(f"Expected a distiller job, got {job_id}")
        if (record.get("rewards") or {}).get("reward") != 1:
            raise InvalidDistillation("The verifier did not report the required reward of 1.")
        if not record.get("app_artifacts_valid") or not record.get("trial_artifacts"):
            raise InvalidDistillation("Harbor did not collect usable application artifacts.")

        # Only selected files from output/ may enter the next task.
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            files.copy(
                source=self.job_path(job_id),
                source_dir=files.trial_artifacts(record) / "app/output",
                destination=output,
                include=KNOWLEDGE_PATHS,
            )
            knowledge = output / "KNOWLEDGE.md"
            if not knowledge.is_file():
                raise InvalidDistillation("The output file KNOWLEDGE.md was missing.")
            try:
                text = knowledge.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise InvalidDistillation("KNOWLEDGE.md was not valid UTF-8.") from exc
            if not text.strip():
                raise InvalidDistillation("KNOWLEDGE.md was blank.")
            self.incumbent = self._with_knowledge(self.incumbent, output)
        self.race_history[-1]["distillation_id"] = job_id

    @staticmethod
    def _with_knowledge(snapshot: bytes, source: Path) -> bytes:
        """Install source/KNOWLEDGE.md at environment/app/KNOWLEDGE.md in a new snapshot.

        The snapshot supplies the code and verifier. On restart it contains
        starter code, while after distillation it contains the current incumbent.
        Remove old knowledge first so deleted files cannot survive a directory copy.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            files.copy(source=snapshot, source_dir=Path("."), destination=root)
            app = root / "environment/app"
            for name in KNOWLEDGE_PATHS:
                files.remove(app / name)
            files.copy(
                source=source,
                source_dir=Path("."),
                destination=app,
                include=KNOWLEDGE_PATHS,
            )
            return files.pack(root)

    # Archived Harbor jobs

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
        logger.info(
            "{} | archived {:.2f} MiB | {} | model {} | reward {} | score {}",
            metadata["id"], len(data) / (1024 * 1024), metadata.get("status"),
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
        for data, metadata in results:
            try:
                self.save_job(data, metadata)
            except OSError as exc:
                if first_error is None:
                    first_error = exc
                continue
            completed.append(metadata)

        if first_error is not None:
            raise first_error
        return completed

    # Race history and search summary

    def record_race(self, result: RaceSummary) -> None:
        """Include this decision in history before any distillation or restart."""
        self.race_history.append(result)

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
