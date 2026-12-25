"""Build input snapshots for future workers.

A snapshot contains task.toml, environment/, tests/ and optional solution/.
The optimizer adds instruction.md and job.yaml for a specific trial. Promotion
brings back only the winning /app. The Dockerfile and verifier stay unchanged.
"""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo import tarball


# Only these workspace entries may travel independently of the implementation.
# A future skills directory can be added here without changing the search loop.
KNOWLEDGE_PATHS = ("AGENTS.md",)
SNAPSHOT_ENTRIES = ("task.toml", "environment", "tests", "solution")


def extract_knowledge(source: Path | bytes, workspace: Path, destination: Path) -> None:
    """Extract just the knowledge under a workspace prefix in a trial or snapshot.

    Read archived trials from disk so historical distillation need not load
    entire trial bundles into memory. A missing notebook leaves an empty folder.
    """
    tarball.extract_tree(source, destination, workspace, entries=KNOWLEDGE_PATHS)


def extract_inputs(data: bytes, destination: Path) -> None:
    """Restore only the task inputs, excluding results and replay settings."""
    tarball.extract_tree(data, destination, entries=SNAPSHOT_ENTRIES)


def winning_snapshot(incumbent: bytes, trial: bytes) -> bytes:
    """Adopt the winning workspace and retain a usable guide for the next race."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        extract_inputs(incumbent, root)
        app = root / "environment" / "app"
        guide = app / "AGENTS.md"
        previous_guide = guide.read_bytes()
        # A winner may have deleted implementation files. Never merge the two trees.
        shutil.rmtree(app)
        tarball.extract_artifact(trial, "/app", app)
        if not any(app.iterdir()):
            raise ValueError("Winning trial has no collected /app workspace")
        # A missing notebook does not affect scoring. Restore the previous
        # project definition only in the snapshot, leaving raw artifacts intact.
        if guide.is_dir():
            shutil.rmtree(guide)
        if not guide.is_file() or not guide.read_text(errors="ignore").strip():
            guide.write_bytes(previous_guide)
        return tarball.pack(root)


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
    """Update knowledge in the snapshot while preserving its implementation."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        extract_inputs(snapshot, root)
        replace_knowledge(root / "environment/app", source)
        return tarball.pack(root)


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
        for name in SNAPSHOT_ENTRIES:
            source = base_task / name
            if source.exists():
                copy_snapshot(source, root / name)
        return tarball.pack(root)
