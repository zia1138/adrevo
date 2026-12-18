"""Portable Harbor experiments. All transport values are ordinary tar.gz bytes.

Each worker stages task/, job.yaml and jobs/ in a local temporary directory.
Packaging promotes task/ to the tar root, includes the original jobs/ tree
and adds metadata.json plus a replayable job.yaml. The same metadata goes
to Ray as a separate return value for quick access to the verifier score.
"""

import json
import shutil
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


TASK_ENTRIES = ("instruction.md", "task.toml", "environment", "tests", "solution")


def write_json(path: Path, data: dict) -> None:
    """Write JSON to a sibling temporary file, then replace the destination atomically."""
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
    """Read the JSON record embedded in a trial or best.tar.gz snapshot.

    Trial records include the submission and result fields documented in
    Archive.metadata and harbor.execute. The best snapshot contains just
    experiment and score. The initial task has no metadata file.
    """
    return json.loads(read_text(data, "metadata.json"))


def extract_task(data: bytes, destination: Path) -> None:
    """Restore only the original task, excluding results and replay settings."""
    extract_tree(data, destination, task_only=True)


def extract_artifact(data: bytes, source: str, destination: Path) -> None:
    """Use the embedded directory to restore an artifact without an external index."""
    directory = read_metadata(data)["directory"]
    extract_tree(data, destination, Path(directory) / "artifacts" / source.lstrip("/"))


def extract_tree(
    data: bytes, destination: Path, prefix: Path = Path("."), *, task_only: bool = False,
) -> None:
    """Restore regular files below prefix, optionally limiting the root to task inputs."""
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not name.is_relative_to(prefix):
                continue
            if task_only and (not name.parts or name.parts[0] not in TASK_ENTRIES):
                continue
            relative = name.relative_to(prefix)
            if relative.parts and (member.isfile() or member.isdir()):
                tar.extract(member.replace(name=str(relative)), destination, filter="data")


def restore_task(
    task: Path, initial: bytes, source: bytes | None, *, guidance: str | None = None,
) -> None:
    """Always restore the Dockerfile and verifier from the original benchmark."""
    extract_task(initial, task)
    restore_app(task / "environment" / "app", initial, source, guidance=guidance)


def restore_app(
    app: Path, initial: bytes, source: bytes | None, *, guidance: str | None,
) -> None:
    """Restore the selected implementation, then overlay any new AGENTS.md."""
    if source is not None:
        # Replace the entire workspace so deleted files stay deleted.
        if app.exists():
            shutil.rmtree(app)
        extract_artifact(source, "/app", app)
        if not any(app.iterdir()):
            raise ValueError("Missing incumbent workspace")
    elif not app.exists():
        extract_tree(initial, app, Path("environment/app"))

    if guidance is not None:
        (app / "AGENTS.md").write_text(guidance)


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


def initial_snapshot(base_task: Path) -> bytes:
    """Freeze the starter files for this search."""
    with TemporaryDirectory() as directory:
        task = Path(directory)
        for name in TASK_ENTRIES:
            source = base_task / name
            if source.exists():
                copy_snapshot(source, task / name)
        write_nop_job(task)
        return pack(task)


def write_nop_job(task: Path) -> None:
    """Use Harbor's nop agent to evaluate a snapshot without editing the workspace."""
    settings = {
        "schema_version": 2, "tasks": [{"path": "./"}],
        "agents": [{"name": "nop"}], "retry": {"max_retries": 0},
    }
    (task / "job.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
