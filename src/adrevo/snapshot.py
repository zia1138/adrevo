"""Build runnable Harbor tasks from the starter, a winner or distilled knowledge.

Snapshots contain the benchmark inputs and a nop replay job. Raw trial logs
and artifacts stay in the archive. Only the workspace evolves between races.
"""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from adrevo import tarball
from adrevo.records import TrialMetadata


# Only these workspace entries may travel independently of the implementation.
# A future skills directory can be added here without changing the search loop.
KNOWLEDGE_PATHS = ("AGENTS.md",)
TASK_ENTRIES = ("instruction.md", "task.toml", "environment", "tests", "solution")


def extract_knowledge(source: Path | bytes, workspace: Path, destination: Path) -> None:
    """Extract just the knowledge under a workspace prefix in a trial or snapshot.

    Read archived trials from disk so historical distillation need not load
    entire trial bundles into memory. A missing notebook leaves an empty folder.
    """
    tarball.extract_tree(source, destination, workspace, entries=KNOWLEDGE_PATHS)


def extract_task(data: bytes, destination: Path) -> None:
    """Restore only the task inputs, excluding results and replay settings."""
    tarball.extract_tree(data, destination, entries=TASK_ENTRIES)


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
        tarball.extract_artifact(trial, "/app", app)
        if not any(app.iterdir()):
            raise ValueError(f"Missing workspace in {winner['id']}")
        # A missing notebook does not affect scoring. Restore the previous
        # project definition only in the snapshot, leaving raw artifacts intact.
        if guide.is_dir():
            shutil.rmtree(guide)
        if not guide.is_file() or not guide.read_text(errors="ignore").strip():
            guide.write_bytes(previous_guide)
        write_nop_job(root)
        tarball.write_json(root / "metadata.json", {
            "source_trial_id": winner["id"], "score": winner["score"],
        })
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
    """Rebuild a runnable benchmark with its original code and new knowledge."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        extract_task(snapshot, root)
        replace_knowledge(root / "environment/app", source)
        write_nop_job(root)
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
        for name in TASK_ENTRIES:
            source = base_task / name
            if source.exists():
                copy_snapshot(source, root / name)
        write_nop_job(root)
        return tarball.pack(root)


def write_nop_job(root: Path) -> None:
    """Use Harbor's nop agent to evaluate a snapshot without editing the workspace."""
    settings = {
        "schema_version": 2, "tasks": [{"path": "./"}],
        "agents": [{"name": "nop"}], "retry": {"max_retries": 0},
    }
    (root / "job.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
