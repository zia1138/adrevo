"""Portable Harbor experiments. All transport values are ordinary tar.gz bytes.

Each worker stages task/, job.yaml and jobs/ in a local temporary directory.
Packaging promotes task/ to the tar root, includes the original jobs/ tree
and adds metadata.json plus a replayable job.yaml. The same metadata goes
to Ray as a separate return value for quick access to the verifier score.
"""

import json
import shutil
import tarfile
import tomllib
from io import BytesIO
from pathlib import Path

import yaml


TASK_ENTRIES = ("instruction.md", "task.toml", "environment", "tests", "solution")


def write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def pack(task: Path, *, extras: tuple[Path, ...] = ()) -> bytes:
    """Build a portable tarball of regular files and directories in memory."""
    def regular(member):
        return member if member.isfile() or member.isdir() else None

    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=3) as tar:
        for path in [*extras, *sorted(task.iterdir())]:
            if path.exists():
                tar.add(path, arcname=path.name, filter=regular)
    return buffer.getvalue()


def package_experiment(root: Path, metadata: dict) -> bytes:
    """Replace worker-local job paths with replay paths and keep original outputs."""
    job = root / "job.yaml"
    settings = yaml.safe_load(job.read_text())
    settings.update(tasks=[{"path": "./"}], jobs_dir="jobs")
    settings.pop("job_name", None)
    job.write_text(yaml.safe_dump(settings, sort_keys=False))
    record = root / "metadata.json"
    write_json(record, metadata)
    # Put metadata first so a reader can locate artifacts without scanning the tar.
    return pack(root / "task", extras=(record, job, root / "jobs"))


def read_text(data: bytes, path: str) -> str:
    """Read a single regular file from a portable experiment."""
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            if member.name == path and member.isfile():
                return tar.extractfile(member).read().decode()
    raise ValueError(f"Missing file in experiment: {path}")


def read_metadata(data: bytes) -> dict:
    return json.loads(read_text(data, "metadata.json"))


def extract_task(data: bytes, destination: Path) -> None:
    """Restore only the original task, excluding results and replay settings."""
    _extract(data, destination, Path("."))


def extract_artifact(data: bytes, source: str, destination: Path) -> None:
    """Use the embedded directory to restore an artifact without an external index."""
    directory = read_metadata(data)["directory"]
    _extract(data, destination, Path(directory) / "artifacts" / source.lstrip("/"))


def _extract(data: bytes, destination: Path, prefix: Path) -> None:
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not name.is_relative_to(prefix):
                continue
            if prefix == Path(".") and (not name.parts or name.parts[0] not in TASK_ENTRIES):
                continue
            relative = name.relative_to(prefix)
            if relative.parts and (member.isfile() or member.isdir()):
                tar.extract(member.replace(name=str(relative)), destination, filter="data")


def restore_task(task: Path, initial: bytes, source: bytes | None) -> None:
    """The initial task always supplies the objective, Dockerfile and verifier."""
    extract_task(initial, task)
    if source is None:
        return

    app = task / "environment" / "app"
    metadata = read_metadata(source)
    if metadata["kind"] == "optimize":
        # Replace the entire workspace so deleted files stay deleted.
        shutil.rmtree(app)
        extract_artifact(source, "/app", app)
        if not any(app.iterdir()):
            raise ValueError(f"Missing workspace in {metadata['id']}")
    elif metadata["kind"] == "distill":
        # A fresh tier inherits the distilled guidance alongside the original code.
        path = f"{metadata['directory']}/artifacts/app/output/AGENTS.md"
        (app / "AGENTS.md").write_text(read_text(source, path))
    else:
        raise ValueError(f"Unexpected starting experiment {metadata['id']}")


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
