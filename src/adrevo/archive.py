"""Durable layout on the shared filesystem.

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
import tarfile
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from adrevo.config import AdrevoConfig, Tier
from adrevo.models import Candidate, HarborJob, RaceResult, RaceSpec, SearchResult, Stage, Trial
from adrevo.project import load_template


def write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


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


def pack(task: Path, output: Path, jobs: Path | None = None) -> None:
    """Atomically publish one portable task and, when present, its original run."""
    def regular(member):
        return member if member.isfile() or member.isdir() else None

    temp = output.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz", compresslevel=3) as tar:
        for path in sorted(task.iterdir()):
            tar.add(path, arcname=path.name, filter=regular)
        if jobs and jobs.is_dir():
            tar.add(jobs, arcname="jobs", filter=regular)
    temp.replace(output)


def extract_tree(source: Path, dest: Path, prefix: str = "") -> None:
    """Restore only regular files below a particular archive path into a fresh tree."""
    dest.mkdir(parents=True)
    base = Path(prefix)
    with tarfile.open(source, "r:gz") as tar:
        for member in tar:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not name.is_relative_to(base):
                continue
            relative = name.relative_to(base)
            if relative.parts and (member.isfile() or member.isdir()):
                tar.extract(member.replace(name=str(relative)), dest, filter="data")


def worker_specs(tier: Tier) -> list[dict]:
    """Expose model identities without handing job settings to the planner."""
    slots = []
    for i, path in enumerate(tier.workers()):
        agent = load_template(path)["agents"][0]
        slots.append({
            "worker_id": i, "job_config": path.name,
            "harness": agent.get("name") or agent.get("import_path"),
            "model": agent.get("model_name"),
        })
    return slots


def experiment_id(path: Path | None) -> str | None:
    return path.name.removesuffix(".tar.gz") if path else None


class Archive:
    """The driver assigns IDs in submission order and publishes files after teardown."""

    def __init__(self, root: Path):
        self.root = root
        self.initial = root / "initial.tar.gz"
        self.best = root / "best.tar.gz"
        self.records = []
        self.races = []

    def initialize(self, config: AdrevoConfig) -> None:
        """Freeze a clean starting point once, excluding project secrets and prior jobs."""
        self.root.mkdir(parents=True)
        (self.root / "experiments").mkdir()
        with TemporaryDirectory(dir=self.root) as directory:
            task = Path(directory)
            for name in ("instruction.md", "task.toml", "environment", "tests", "solution"):
                source = config.base_task / name
                if source.exists():
                    copy_snapshot(source, task / name)
            job = {
                "schema_version": 2, "tasks": [{"path": "./"}],
                "agents": [{"name": "nop"}], "retry": {"max_retries": 0},
                "artifacts": workspace_artifacts(task),
            }
            (task / "job.yaml").write_text(yaml.safe_dump(job, sort_keys=False))
            pack(task, self.initial)

    @contextmanager
    def starting_task(self, incumbent: Candidate | None, guidance: Path | None):
        """Inherit the entire winning workspace or reset code and transfer AGENTS.md."""
        with TemporaryDirectory(dir=self.root, prefix=".start-") as directory:
            task = Path(directory) / "task"
            extract_tree(self.initial, task)
            app = task / "environment" / "app"
            if incumbent:
                # Replacement preserves deletions. Overlaying would revive stale files.
                shutil.rmtree(app)
                self.restore_artifact(incumbent.experiment, app)
                if not any(app.iterdir()):
                    raise ValueError(f"Missing workspace in {incumbent.experiment}")
            elif guidance:
                output = Path(directory) / "distilled"
                self.restore_artifact(guidance, output, "app/output")
                shutil.copyfile(output / "AGENTS.md", app / "AGENTS.md")
            yield task

    @staticmethod
    def restore_artifact(experiment: Path, dest: Path, artifact: str = "app") -> None:
        with tarfile.open(experiment, "r:gz") as tar:
            metadata = json.load(tar.extractfile("metadata.json"))
        extract_tree(experiment, dest, f"{metadata['directory']}/artifacts/{artifact}")

    def publish_best(self, candidate: Candidate) -> None:
        with self.starting_task(candidate, None) as task:
            write_json(task / "metadata.json", {
                "experiment": experiment_id(candidate.experiment), "score": candidate.score,
            })
            pack(task, self.best)

    def job(self, path: Path, template: Path, stage: Stage, slot: int) -> HarborJob:
        """Record lineage inside the tarball so a copied experiment remains identifiable."""
        race = stage.race
        index = len(self.records) + slot + 1
        dest = self.root / "experiments" / f"{index:06d}-{stage.kind}.tar.gz"
        meta = {
            "id": experiment_id(dest), "kind": stage.kind, "worker": slot,
            "job_template": template.name, "round": stage.round_no,
            "distillation_id": experiment_id(race.guidance if race else stage.prior),
        }
        if race:
            parent = race.incumbent
            meta.update(
                campaign=race.campaign, tier=race.tier.name, race=race.number,
                parent_id=experiment_id(parent.experiment) if parent else None,
                parent_score=parent.score if parent else None,
            )
            if stage.kind == "optimize":
                meta["strategy_id"] = next(
                    row["id"] for row in reversed(self.records)
                    if row.get("race") == race.number and
                    (row["kind"] == "portfolio" or row["worker"] == slot)
                )
        else:
            meta["races"] = [r["number"] for r in self.races]
        return HarborJob(path, dest, meta)

    def save_trial(self, job: HarborJob, trial: Trial) -> Trial:
        """Keep original jobs/trial intact. A replay gets a fresh Harbor job name."""
        work = job.yaml.parent
        task = work / "task"
        settings = yaml.safe_load(job.yaml.read_text())
        settings.update(tasks=[{"path": "./"}], jobs_dir="jobs")
        settings.pop("job_name", None)
        (task / "job.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
        relative = trial.directory.relative_to(work) if trial.directory else None
        record = {**job.metadata, **asdict(trial), "directory": str(relative) if relative else None}
        record.pop("experiment")
        write_json(task / "metadata.json", record)
        pack(task, job.destination, work / "jobs")
        self.records.append(record)
        with (self.root / "experiments.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        return replace(trial, directory=None, experiment=job.destination)

    def save_outcome(self, spec: RaceSpec, result: RaceResult, reason: str) -> None:
        self.races.append({
            "number": spec.number, "campaign": spec.campaign, "tier": spec.tier.name,
            "winner": experiment_id(result.winner.experiment) if result.winner else None,
            "score": result.winner.score if result.winner else None,
            "improved": result.improved, "stop_reason": reason,
            "min_gain": spec.tier.min_gain, "stop_policy": spec.tier.stop_policy,
            "race_seconds": spec.tier.race_seconds, "grace_seconds": spec.tier.grace_seconds,
        })

    def save_summary(self, result: SearchResult) -> None:
        write_json(self.root / "search.json", {
            "best": experiment_id(result.best.experiment) if result.best else None,
            "best_score": result.best.score if result.best else None,
            "distillation": experiment_id(result.guidance),
            "races": self.races,
        })

    def evidence(self, dest: Path, race_no: int | None = None) -> None:
        """Extract only outputs and instructions. Never embed previous task inputs or jobs."""
        dest.mkdir(parents=True)
        races = [r for r in self.races if race_no is None or r["number"] == race_no]
        numbers = {r["number"] for r in races}
        write_json(dest / "outcomes.json", {"races": races})
        for record in self.records:
            if record.get("race") not in numbers:
                continue
            name = record["id"]
            path = self.root / "experiments" / f"{name}.tar.gz"
            directory = record["directory"]
            with tarfile.open(path, "r:gz") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    relative = member.name
                    if relative.startswith(f"{directory}/"):
                        relative = relative.removeprefix(f"{directory}/")
                        if not (relative.startswith("artifacts/") or relative in (
                            "agent/trajectory.json", "verifier/test-stdout.txt"
                        )):
                            continue
                    elif relative not in ("metadata.json", "instruction.md"):
                        continue
                    tar.extract(member.replace(name=relative), dest / name, filter="data")


def workspace_artifacts(task: Path, requested: list | None = None) -> list[str]:
    """Respect exclusions on a task-defined /app artifact."""
    artifacts = tomllib.loads((task / "task.toml").read_text()).get("artifacts", [])
    for entry in artifacts + (requested or []):
        source = entry if isinstance(entry, str) else entry["source"]
        if source.rstrip("/") == "/app":
            if isinstance(entry, dict) and entry.get("destination") not in (None, "app"):
                raise ValueError("The /app workspace must be collected at artifacts/app")
            return []
    return ["/app"]
