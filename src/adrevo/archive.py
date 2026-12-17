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
import shutil
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from adrevo.config import AdrevoConfig, Tier
from adrevo.experiment import TASK_ENTRIES, pack, restore_task, workspace_artifacts, write_json


def write_bytes(path: Path, data: bytes) -> None:
    """Publish complete bytes in a single rename on the driver's filesystem."""
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_snapshot(source: Path, dest: Path) -> None:
    """Do not follow agent-created links into the host filesystem."""
    if source.is_symlink():
        raise ValueError(f"Unexpected snapshot link at {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        def ignore(directory, names):
            return [name for name in names if (Path(directory) / name).is_symlink()]

        shutil.copytree(source, dest, ignore=ignore)
    else:
        shutil.copy2(source, dest)


class Archive:
    """Driver-owned search state and persistence. Never send this object to Ray.

    Only active snapshots stay in memory. The history consists of JSON records
    keyed by submission ID. All attempts, including interrupted ones, have
    their own standalone tarball whenever the worker returned a result.
    """

    def __init__(self, config: AdrevoConfig):
        self.config = config
        self.root = config.archive
        self.root.mkdir(parents=True)
        (self.root / "experiments").mkdir()
        self.sequence = count(1)
        self.experiments: dict[str, dict] = {}
        self.races: list[dict] = []
        self.campaign = 0
        self.recent: dict | None = None

        self.initial = self.save_initial(config.base_task)
        self.incumbent: bytes | None = None
        self.best: bytes | None = None
        self.guidance: bytes | None = None
        self.incumbent_id: str | None = None
        self.best_id: str | None = None
        self.guidance_id: str | None = None

    @property
    def incumbent_score(self) -> float | None:
        return self.experiments[self.incumbent_id]["score"] if self.incumbent_id else None

    @property
    def best_score(self) -> float | None:
        return self.experiments[self.best_id]["score"] if self.best_id else None

    def reset_tier(self) -> None:
        """Release the incumbent before distilling from the original code."""
        self.incumbent = None
        self.incumbent_id = None
        self.recent = None

    def select(self, winner: dict, *, promote: bool, new_best: bool) -> None:
        """Load the selected trial once, even when it fills both roles."""
        trial_id = winner["id"]
        data = self.load(trial_id)
        if promote:
            self.incumbent = data
            self.incumbent_id = trial_id
        if new_best:
            self.best = data
            self.best_id = trial_id
            self.publish_best()

    def metadata(
        self, kind: str, template: Path, tier: Tier | None = None,
        slot: int = 0, round_no: int | None = None,
    ) -> dict:
        """Assign each worker a stable ID and capture its starting point before launch."""
        record = {
            "id": f"{next(self.sequence):06d}-{kind}", "kind": kind,
            "job_template": template.name, "coordination": self.config.coordination,
            "worker": slot, "round": round_no, "distillation_id": self.guidance_id,
        }
        if tier is not None:
            record.update(
                campaign=self.campaign, tier=tier.name, race=len(self.races) + 1,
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
        write_json(self.root / "search.json", {
            "best": self.best_id, "best_score": self.best_score,
            "distillation": self.guidance_id, "races": self.races,
        })

    def save_initial(self, base_task: Path) -> bytes:
        """Freeze the starter task once. Only the driver needs the project files."""
        destination = self.root / "initial.tar.gz"
        with TemporaryDirectory() as directory:
            task = Path(directory)
            for name in TASK_ENTRIES:
                source = base_task / name
                if source.exists():
                    copy_snapshot(source, task / name)
            write_nop_job(task)
            data = pack(task)
        write_bytes(destination, data)
        return data

    def publish_best(self) -> None:
        """Build the runnable nop snapshot from the best verified output."""
        with TemporaryDirectory() as directory:
            task = Path(directory) / "task"
            restore_task(task, self.initial, self.best)
            write_nop_job(task)
            write_json(task / "metadata.json", {"experiment": self.best_id, "score": self.best_score})
            write_bytes(self.root / "best.tar.gz", pack(task))


def write_nop_job(task: Path) -> None:
    """Use Harbor's nop agent to evaluate a snapshot without editing the workspace."""
    settings = {
        "schema_version": 2, "tasks": [{"path": "./"}],
        "agents": [{"name": "nop"}], "retry": {"max_retries": 0},
        "artifacts": workspace_artifacts(task),
    }
    (task / "job.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
