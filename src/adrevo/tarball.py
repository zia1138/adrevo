"""Portable Harbor trials and task snapshots. All transport values are ordinary tar.gz bytes.

The worker's temporary directory is the Harbor task and the archive root.
Packaging keeps jobs/ in place, adds metadata.json and rewrites job.yaml
with relative paths for replay. The same metadata goes
to Ray as a separate return value for quick access to the verifier score.
"""

import json
import shutil
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from adrevo.records import TrialMetadata


# Only these workspace entries may travel independently of the implementation.
# A future skills directory can be added here without changing the search loop.
KNOWLEDGE_PATHS = ("AGENTS.md",)
TASK_ENTRIES = ("instruction.md", "task.toml", "environment", "tests", "solution")


def write_json(path: Path, data: object) -> None:
    """Write JSON to a sibling temporary file, then replace the destination atomically."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def pack(root: Path) -> bytes:
    """Build a portable tarball of regular files and directories in memory."""
    def regular(member):
        return member if member.isfile() or member.isdir() else None

    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=3) as tar:
        # Put metadata first so readers can locate artifacts without scanning jobs/.
        for path in sorted(root.iterdir(), key=lambda p: (p.name != "metadata.json", p.name)):
            tar.add(path, arcname=path.name, filter=regular)
    return buffer.getvalue()


def package_trial(root: Path, metadata: TrialMetadata) -> bytes:
    """Replace worker-local job paths with replay paths and keep original outputs."""
    job = root / "job.yaml"
    settings = yaml.safe_load(job.read_text())
    settings.update(tasks=[{"path": "./"}], jobs_dir="jobs")
    settings.pop("job_name", None)
    job.write_text(yaml.safe_dump(settings, sort_keys=False))
    write_json(root / "metadata.json", metadata)
    return pack(root)


def read_file(data: bytes, path: str) -> bytes | None:
    """Return a regular file's contents, distinguishing an empty file from a deletion."""
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            if member.name == path and member.isfile():
                return tar.extractfile(member).read()
    return None


def read_text(data: bytes, path: str) -> str:
    """Read a required text file from a tarball."""
    contents = read_file(data, path)
    if contents is None:
        raise ValueError(f"Missing file in tarball: {path}")
    return contents.decode()


def read_metadata(data: bytes) -> dict:
    """Read the JSON record embedded in a trial or best.tar.gz snapshot.

    Trial records include the submission and result fields documented in
    Archive.create_metadata and harbor.execute. The best snapshot contains just
    source_trial_id and score. The initial task has no metadata file.
    """
    return json.loads(read_text(data, "metadata.json"))


def extract_knowledge(source: Path | bytes, workspace: Path, destination: Path) -> None:
    """Extract just the knowledge under a workspace prefix in a trial or snapshot.

    Read archived trials from disk so historical distillation need not load
    entire trial bundles into memory. A missing notebook leaves an empty folder.
    """
    extract_tree(source, destination, workspace, entries=KNOWLEDGE_PATHS)


def extract_task(data: bytes, destination: Path) -> None:
    """Restore only the task inputs, excluding results and replay settings."""
    extract_tree(data, destination, entries=TASK_ENTRIES)


def extract_artifact(data: bytes, source: str, destination: Path) -> None:
    """Use the embedded directory to restore an artifact without an external index."""
    metadata = read_metadata(data)
    # Older trial tarballs stored this path under "directory".
    directory = metadata.get("harbor_trial_dir") or metadata.get("directory")
    if not directory:
        raise ValueError("Trial has no Harbor output directory")
    extract_tree(data, destination, Path(directory) / "artifacts" / source.lstrip("/"))


def extract_tree(
    data: bytes | Path, destination: Path, prefix: Path = Path("."), *,
    entries: tuple[str, ...] | None = None,
) -> None:
    """Restore files under prefix, optionally selecting top-level entries.

    Snapshots arrive as bytes. Read historical trials directly from disk to
    avoid loading the full archive into memory for a single notebook.
    """
    destination.mkdir(parents=True, exist_ok=True)
    source = tarfile.open(data) if isinstance(data, Path) else tarfile.open(fileobj=BytesIO(data))
    with source as tar:
        for member in tar:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not name.is_relative_to(prefix):
                continue
            relative = name.relative_to(prefix)
            if not relative.parts or not (member.isfile() or member.isdir()):
                continue
            if entries is not None and relative.parts[0] not in entries:
                continue
            tar.extract(member.replace(name=str(relative)), destination, filter="data")


def winning_snapshot(incumbent: bytes, trial: bytes, winner: TrialMetadata) -> bytes:
    """Adopt the winning workspace and retain a usable guide for the next race."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        extract_task(incumbent, root)
        app = root / "environment" / "app"
        guide = app / "AGENTS.md"
        previous_guide = guide.read_bytes()
        # A winner may have deleted implementation files. Never merge the two trees.
        shutil.rmtree(app)
        extract_artifact(trial, "/app", app)
        if not any(app.iterdir()):
            raise ValueError(f"Missing workspace in {winner['id']}")
        # A missing notebook does not affect scoring. Restore the previous
        # project definition only in the snapshot, leaving raw artifacts intact.
        if guide.is_dir():
            shutil.rmtree(guide)
        if not guide.is_file() or not guide.read_text(errors="ignore").strip():
            guide.write_bytes(previous_guide)
        write_nop_job(root)
        write_json(root / "metadata.json", {"source_trial_id": winner["id"], "score": winner["score"]})
        return pack(root)


def replace_knowledge(workspace: Path, source: Path) -> None:
    """Replace only designated knowledge entries, including intentional deletions."""
    for name in KNOWLEDGE_PATHS:
        target = workspace / name
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)
        if (source / name).exists():
            copy_snapshot(source / name, target)


def with_knowledge(snapshot: bytes, source: Path) -> bytes:
    """Rebuild a runnable benchmark with its original code and new knowledge."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        extract_task(snapshot, root)
        replace_knowledge(root / "environment/app", source)
        write_nop_job(root)
        return pack(root)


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
        root = Path(directory)
        for name in TASK_ENTRIES:
            source = base_task / name
            if source.exists():
                copy_snapshot(source, root / name)
        write_nop_job(root)
        return pack(root)


def write_nop_job(root: Path) -> None:
    """Use Harbor's nop agent to evaluate a snapshot without editing the workspace."""
    settings = {
        "schema_version": 2, "tasks": [{"path": "./"}],
        "agents": [{"name": "nop"}], "retry": {"max_retries": 0},
    }
    (root / "job.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
