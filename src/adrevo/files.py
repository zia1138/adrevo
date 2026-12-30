"""Copy selected files between directories, snapshots and archived Harbor jobs.

Follow an existing knowledge file through a job. The paths on either side of the container
are relative to the same temporary task root on the Ray worker.

    Before Harbor    environment/app/KNOWLEDGE.md
    In the container /app/KNOWLEDGE.md
    After Harbor     jobs/<job>/<trial>/artifacts/app/KNOWLEDGE.md

The input and collected copy coexist in the archived job. A snapshot
contains only reusable task inputs. See harbor.py for the full job layout.
"""

import json
import os
import shutil
import tarfile
from collections.abc import Generator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo.records import JobMetadata


# These files travel independently of the implementation on restart or distillation.
KNOWLEDGE_PATHS = ("KNOWLEDGE.md",)
# All roles share the same project instructions throughout the search.
INSTRUCTION_PATHS = ("OBJECTIVE.md", "PLANNER.md", "DISTILLER.md")
# Per-job evidence stays in the archive, outside snapshots and implementation diffs.
TRANSIENT_PATHS = ("OBSERVATIONS.md", "history", "output")
# Every archived job stores its driver record at the root.
JOB_METADATA = "adrevo_metadata.json"


@contextmanager
def temp_dir(prefix: str | None = None) -> Generator[Path]:
    """Yield a resolved working directory, persisting under ADREVO_DEBUG_DIR if set."""
    debug_root = os.environ.get("ADREVO_DEBUG_DIR")
    if debug_root:
        debug_path = Path(debug_root).resolve()
        debug_path.mkdir(parents=True, exist_ok=True)
        dir_arg: str | None = str(debug_path)
    else:
        dir_arg = None

    with TemporaryDirectory(prefix=prefix, dir=dir_arg, delete=not debug_root) as directory:
        yield Path(directory).resolve()


def trial_artifacts(metadata: JobMetadata) -> Path:
    """Return jobs/<job>/<trial>/artifacts relative to the archived job root.

    Append "app" for the collected /app or "app/output" for deliverables.
    An interrupted job may have no artifacts directory.
    """
    directory = metadata.get("trial_artifacts")
    if not directory:
        raise ValueError(f"No trial artifacts for {metadata['id']}")
    return Path(directory)


def remove(path: Path) -> None:
    """Remove a file or directory tree if present, without following symlinks."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    """Write JSON to a sibling temporary file, then replace the destination atomically."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def pack(root: Path) -> bytes:
    """Pack the contents of root as tar.gz bytes, omitting root's own name.

    For example, /tmp/worker/task.toml becomes task.toml when root is
    /tmp/worker. Copying from Path(".") restores that same layout anywhere.
    """
    def regular(member):
        return member if member.isfile() or member.isdir() else None

    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=3) as tar:
        # Put metadata first so readers can locate artifacts without scanning jobs/.
        for path in sorted(root.iterdir(), key=lambda p: (p.name != JOB_METADATA, p.name)):
            tar.add(path, arcname=path.name, filter=regular)
    return buffer.getvalue()


def copy(
    *,
    source: Path | bytes,
    source_dir: Path,
    destination: Path,
    include: tuple[str, ...] | None = None,
) -> None:
    """Copy the contents of source_dir into destination, preserving relative paths.

    source is a directory, a path to a tar file, or tar bytes. source_dir is
    relative to its root. Use Path(".") to start at the root itself.

    Example with source_dir=Path("environment/app"), destination=Path("notes")
    and include=("KNOWLEDGE.md", "skills"):

        Source before and after                 Destination after
        environment/app/KNOWLEDGE.md            notes/KNOWLEDGE.md
        environment/app/skills/packing.md       notes/skills/packing.md
        environment/app/main.py                 (omitted)

    The source_dir prefix disappears. include selects names immediately
    beneath it, including all descendants of selected directories. None
    selects everything, an empty tuple selects nothing, and missing names
    are skipped.

    Create destination even when nothing matches. Replace matching files and
    leave unrelated files alone. Skip links and special files.
    """
    if source_dir.is_absolute() or ".." in source_dir.parts:
        raise ValueError(f"Expected a relative source directory: {source_dir}")
    if include is not None:
        for name in include:
            if Path(name).name != name or name in ("", ".."):
                raise ValueError(f"Expected a direct child name: {name!r}")

    destination.mkdir(parents=True, exist_ok=True)
    if isinstance(source, Path) and source.is_dir():
        folder = source
        for part in source_dir.parts:
            folder = folder / part
            if folder.is_symlink():
                return
        if folder.is_dir():
            _copy_directory(folder, destination, include)
        return

    # Read archived jobs directly from disk without loading trajectories into RAM.
    if isinstance(source, Path):
        archive = tarfile.open(source)
    else:
        archive = tarfile.open(fileobj=BytesIO(source))
    with archive as tar:
        for member in tar:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not name.is_relative_to(source_dir):
                continue
            relative = name.relative_to(source_dir)
            if not relative.parts or not (member.isfile() or member.isdir()):
                continue
            if include is not None and relative.parts[0] not in include:
                continue
            tar.extract(member.replace(name=str(relative)), destination, filter="data")


def _copy_directory(folder: Path, destination: Path, include: tuple[str, ...] | None) -> None:
    """Apply the selection once, then copy each selected directory recursively."""
    for path in folder.iterdir():
        if include is not None and path.name not in include:
            continue
        if path.is_symlink():
            continue
        target = destination / path.name
        if target.is_symlink():
            raise ValueError(f"Refusing to overwrite a link: {target}")
        if path.is_dir():
            if destination.resolve().is_relative_to(path.resolve()):
                raise ValueError(f"Cannot copy {path} into itself")
            target.mkdir(exist_ok=True)
            _copy_directory(path, target, None)
        elif path.is_file():
            if target.is_dir():
                raise IsADirectoryError(target)
            shutil.copy2(path, target)
