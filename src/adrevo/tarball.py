"""Portable Harbor trials and task snapshots. All transport values are ordinary tar.gz bytes.

The worker's temporary directory is the Harbor task and the archive root.
Packaging keeps jobs/ in place, adds metadata.json and rewrites job.yaml
with relative paths for replay. The same metadata goes
to Ray as a separate return value for quick access to the verifier score.
"""

import json
import tarfile
from io import BytesIO
from pathlib import Path

import yaml

from adrevo.records import TrialMetadata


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
    """Extract the contents of an archive directory into destination.

    data is either the tarball bytes or a path to a tarball on disk.
    prefix selects a directory inside the archive and defaults to its root.
    Each output path is relative to that directory. For example, with
    prefix=Path("environment/app"), the archive member
    environment/app/src/main.py becomes destination / "src/main.py".

    entries optionally limits extraction to names directly under prefix.
    With the same prefix, entries=("AGENTS.md", "src") selects the guide
    and everything under src/. The default includes all files and directories
    below prefix. Links, absolute paths and paths containing ".." are skipped.

    Create destination even if nothing matches. Existing files at matching
    paths may be overwritten. Unrelated files remain in place.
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
