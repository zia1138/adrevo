"""Move task inputs and trial history between Ray nodes as separate ZIPs.

A task ZIP is the input to a future Harbor run. A trial ZIP is a record
of a run that already happened. Keeping them separate prevents a child
from inheriting all of its ancestors' logs and intermediate edits.
"""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from adrevo.config import JobSpec


def zip_trial(job_dir: Path) -> bytes:
    """Ship logs, trajectories, workspace revisions and artifacts back to the driver.

    Keep this out of the next task's build context. The job directory may also
    contain agent-created links or special files, which we never follow.
    """
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(job_dir.rglob("*")):
            if not path.is_symlink() and path.is_file():
                archive.write(path, path.relative_to(job_dir))
    return buffer.getvalue()


def zip_task(task_dir: Path, ladder: tuple[JobSpec, ...]) -> bytes:
    """Package the seed or a verified child as a self-contained Harbor task.

    Keep every referenced YAML under its original name. A later claim starts
    at rank zero even when a more expensive job produced the parent. The
    driver sends the ladder order and lease limits separately via Ray.
    """
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for job in ladder:
            archive.write(task_dir / job.job_file, job.job_file)
        for name in ("task.toml", "instruction.md"):
            archive.write(task_dir / name, name)

        # Include only the Harbor task directories. A project can also contain
        # previous jobs and results that should stay on the driver's machine.
        for folder in ("environment", "tests", "solution"):
            for path in sorted((task_dir / folder).rglob("*")):
                relative = path.relative_to(task_dir)
                if {".venv", "__pycache__", ".git"} & set(relative.parts):
                    continue
                if path.is_symlink():
                    raise ValueError(f"Expected a regular task file: {relative}")
                if path.is_file():
                    archive.write(path, relative)
    return buffer.getvalue()


def unpack_task(task_zip: bytes, task_dir: Path) -> None:
    """Unpack a ZIP created by zip_task, restoring executable scripts."""
    with ZipFile(BytesIO(task_zip)) as archive:
        for member in archive.infolist():
            path = Path(archive.extract(member, task_dir))
            # ZipFile.extract drops Unix execute permissions. Recover them
            # from the stored mode so scripts such as tests/test.sh can run.
            if (member.external_attr >> 16) & 0o111:
                path.chmod(0o755)
