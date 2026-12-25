"""Build reusable Harbor task inputs. Job records and trial artifacts stay in the archive."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo import files
from adrevo.records import JobMetadata


# These files travel independently of the implementation on restart or distillation.
# A future skills directory can be included here.
KNOWLEDGE_PATHS = ("AGENTS.md",)
ROLE_GUIDES = ("PLANNER.md", "DISTILLER.md")


def _remove(path: Path) -> None:
    """Remove a file or directory from a temporary copy of the task."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def clear_job_files(app: Path) -> None:
    """Keep transient evidence and deliverables out of every reusable snapshot."""
    _remove(app / "history")
    _remove(app / "output")


def initial_snapshot(task: Path) -> bytes:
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
        clear_job_files(root / "environment/app")
        return files.pack(root)


def winning_snapshot(incumbent: bytes, winning_job: Path, metadata: JobMetadata) -> bytes:
    """Promote the winner's collected app into the next task's environment.

    The first copy restores the incumbent snapshot, including its original
    Dockerfile and tests. The second copy replaces only environment/app/.
    For example, the winning implementation moves between these paths:

        Winning job    jobs/<job>/<trial>/artifacts/app/main.py
        New snapshot   environment/app/main.py

    The winning job's own environment/app/main.py is its starting version.
    Both versions remain in the archived job.
    """
    with TemporaryDirectory() as directory:
        root = Path(directory)
        files.copy(source=incumbent, source_dir=Path("."), destination=root)
        app = root / "environment/app"
        guide = app / "AGENTS.md"
        previous_guide = guide.read_bytes()
        roles = {name: (app / name).read_bytes() for name in ROLE_GUIDES}

        # Replace the whole app so files deleted by the optimizer stay deleted.
        shutil.rmtree(app)
        files.copy(
            source=winning_job,
            source_dir=files.trial_artifacts(metadata) / "app",
            destination=app,
        )
        clear_job_files(app)
        if not any(app.iterdir()):
            raise ValueError(f"Missing /app artifacts in {metadata['id']}")

        # Only the optimizer's notebook evolves. Preserve the project-owned
        # role guides and recover the previous notebook if the winner omitted it.
        for name, contents in roles.items():
            _remove(app / name)
            (app / name).write_bytes(contents)
        if not guide.is_file() or not guide.read_text(errors="ignore").strip():
            _remove(guide)
            guide.write_bytes(previous_guide)
        return files.pack(root)


def with_knowledge(snapshot: bytes, source: Path) -> bytes:
    """Install source/AGENTS.md at environment/app/AGENTS.md in a new snapshot.

    The snapshot supplies the code and verifier. On restart it contains
    starter code, while after distillation it contains the current incumbent.
    Remove old knowledge first so deleted files cannot survive a directory copy.
    """
    with TemporaryDirectory() as directory:
        root = Path(directory)
        files.copy(source=snapshot, source_dir=Path("."), destination=root)
        app = root / "environment/app"
        for name in KNOWLEDGE_PATHS:
            _remove(app / name)
        files.copy(
            source=source,
            source_dir=Path("."),
            destination=app,
            include=KNOWLEDGE_PATHS,
        )
        return files.pack(root)
