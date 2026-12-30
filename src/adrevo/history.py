"""Build temporary evidence from archived optimizer jobs on the driver.

The planner and distiller get each experiment's optional observations, assignment,
outcome and available implementation diff. Full logs stay in the archive.
"""

import subprocess
from pathlib import Path
from tempfile import TemporaryFile

from loguru import logger

from adrevo import files, harbor
from adrevo.archive import Archive
from adrevo.records import JobMetadata, RaceSummary


# Leave room for the notes and outcomes even when comparing many large rewrites.
MAX_JOB_DIFF_BYTES = 32 * 1024
MAX_HISTORY_DIFF_BYTES = 256 * 1024

# Match at any depth in both temporary trees. Keep dependency manifests
# visible and leave the archived files and promoted application untouched.
DIFF_EXCLUDES = (
    "*.lock", "package-lock.json", "pnpm-lock.yaml", "bun.lockb",
    ".git", ".venv", "venv", "node_modules",
    "__pycache__", "*.pyc", "*.pyo", "*.egg-info",
    ".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".uv-cache",
    ".tox", ".nox", ".ipynb_checkpoints", ".DS_Store",
)


def build_history(archive: Archive, races: list[RaceSummary]) -> bytes:
    """Pack <job-id>/EXPERIMENTS.md and optional CHANGES.diff for /app/history/.

    For each archived optimizer job, build two independent views:

    - read_observations() reads the optimizer's submitted OBSERVATIONS.md.
      write_experiment() combines any observations with the assigned strategy
      and evaluation outcome in EXPERIMENTS.md, even if no files were collected.
    - write_changes() compares that job's starting and submitted code, excluding
      OBSERVATIONS.md and KNOWLEDGE.md. Recent races get the diff budget first.

    The planner and distiller receive this history alongside the current
    application. Building history leaves accumulated KNOWLEDGE.md unchanged.
    """
    remaining = MAX_HISTORY_DIFF_BYTES
    with files.temp_dir(prefix="adrevo-history-") as root:
        history = root / "history"
        history.mkdir()
        if not races:
            return files.pack(history)

        # Read the /app exclusions from the same task.toml that Harbor used.
        # write_changes() filters both directories so a file like results.json
        # skipped during collection won't appear as a deletion in CHANGES.diff.
        files.copy(
            source=archive.initial_snapshot, source_dir=Path("."),
            destination=root, include=("task.toml",),
        )
        excludes = harbor.app_excludes(root / "task.toml")

        for race in reversed(races):
            for job_id in race["optimizer_ids"]:
                record = archive.job_history[job_id]
                folder = history / job_id
                folder.mkdir()
                job = archive.job_path(job_id)

                # Every job gets EXPERIMENTS.md, even when no files were collected.
                observations = read_observations(job, record)
                write_experiment(folder, record, race, observations)

                # The size budget applies only to implementation diffs.
                if (
                    remaining > 0
                    and record.get("trial_artifacts")
                    and record.get("app_artifacts_valid")
                ):
                    remaining -= write_changes(
                        job, record, folder, excludes, min(remaining, MAX_JOB_DIFF_BYTES),
                    )
        return files.pack(history)


def read_observations(job: Path, record: JobMetadata) -> str:
    """Read jobs/<job>/<trial>/artifacts/app/OBSERVATIONS.md from one optimizer.

    Return an empty string if the file is missing, blank or was never collected.
    """
    if not record.get("trial_artifacts"):
        return ""

    with files.temp_dir(prefix="adrevo-observations-") as root:
        files.copy(
            source=job, source_dir=files.trial_artifacts(record) / "app",
            destination=root, include=("OBSERVATIONS.md",),
        )
        notes = root / "OBSERVATIONS.md"
        if not notes.is_file():
            return ""
        return notes.read_text(encoding="utf-8", errors="replace").strip()


def write_changes(
    job: Path, record: JobMetadata, folder: Path, excludes: list[str], limit: int,
) -> int:
    """Compare the starting and submitted applications from the same archived job.

    Compare environment/app/ with jobs/<job>/<trial>/artifacts/app/ after
    filtering both temporary copies. Transient OBSERVATIONS.md belongs only
    in the experiment summary. Return the bytes written to CHANGES.diff,
    or zero if the comparison was unavailable.
    """
    with files.temp_dir(prefix="adrevo-diff-") as work:
        files.copy(source=job, source_dir=Path("environment/app"), destination=work / "before")
        files.copy(
            source=job, source_dir=files.trial_artifacts(record) / "app",
            destination=work / "after",
        )

        patterns = list(DIFF_EXCLUDES)
        patterns.extend(pattern for pattern in excludes if Path(pattern).parts)
        for app in (work / "before", work / "after"):
            # OBSERVATIONS.md is transient. Its contents belong in EXPERIMENTS.md
            # and are excluded from both sides of CHANGES.diff via TRANSIENT_PATHS.
            for name in (*files.INSTRUCTION_PATHS, *files.KNOWLEDGE_PATHS, *files.TRANSIENT_PATHS):
                files.remove(app / name)
            for directory, directories, names in app.walk():
                for name in directories.copy() + names:
                    path = directory / name
                    relative = path.relative_to(app)
                    if any(relative.match(pattern) for pattern in patterns):
                        if name in directories:
                            directories.remove(name)
                        files.remove(path)

        # Git exits 1 for differences. Spool large patches outside the history tar.
        try:
            with TemporaryFile() as output:
                result = subprocess.run(
                    ["git", "diff", "--no-index", "--no-ext-diff", "--no-textconv",
                     "--no-color", "--no-renames", "--", "before", "after"],
                    cwd=work, stdout=output, stderr=subprocess.DEVNULL, timeout=30,
                )
                if result.returncode not in (0, 1):
                    logger.warning("{} | git diff exited with {}", folder.name, result.returncode)
                    return 0
                output.seek(0)
                patch = output.read(limit + 1)
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("{} | diff unavailable: {}", folder.name, exc)
            return 0

    if not patch:
        patch = b"No changes were detected in the files included in this comparison.\n"
    if len(patch) > limit:
        marker = b"\n[Diff truncated]\n"
        if limit < len(marker):
            return 0
        patch = patch[:limit - len(marker)] + marker
    (folder / "CHANGES.diff").write_bytes(patch)
    return len(patch)


def describe_outcome(record: JobMetadata, race: RaceSummary) -> str:
    """Explain what the submission established. Higher scores are better."""
    start = race["incumbent_score"]
    score = record["score"]
    valid = (record.get("rewards") or {}).get("valid")

    # Use any verified result even if the worker was interrupted during shutdown.
    if score is not None:
        if start is None:
            return f"The solution scored {score}. No verified starting score was available."
        if score == start:
            return f"The solution scored {score}, unchanged from the starting score."
        if score < start:
            return f"The solution scored {score}, below the starting score of {start}."
        return f"The solution improved the score from {start} to {score}."

    if valid == 0:
        return "The solution failed the correctness checks."
    if valid == 1 and not record.get("app_artifacts_valid"):
        return "The solution passed the checks, but its code was unavailable for reuse."
    if record.get("status") == "cancelled_before_start":
        return "This experiment never started. The proposed strategy remains untested."
    if record.get("interrupted"):
        # Report the deadline, since a late start can shorten the available time.
        if race["stop_reason"] == "deadline":
            return (
                f"The {race['race_seconds']:g}-second time limit expired before the "
                "experiment produced a verified result. The outcome is inconclusive."
            )
        if race["stop_reason"] in ("first_win", "grace"):
            return (
                "The experiment was stopped early because another approach succeeded. "
                "We don't know whether this approach worked."
            )
    return "No usable score was recorded. This run cannot establish whether the strategy worked."


def write_experiment(
    folder: Path, record: JobMetadata, race: RaceSummary, observations: str,
) -> None:
    """Write EXPERIMENTS.md with the assignment, optional notes and outcome.

    Omit the observations section when the optimizer supplied no notes.
    The outcome reports the verified result or explains why none is available.
    """
    lines = []
    if strategy := record.get("strategy"):
        lines.extend(["## Assigned strategy", "", strategy, ""])
    if observations:
        lines.extend(["## Observations", "", observations, ""])
    lines.extend(["## Experiment outcome", "", describe_outcome(record, race)])

    if race["incumbent_score"] is None and record["score"] is None:
        lines.append("No verified starting score was available.")

    # Elapsed time covers only the final attempt, including setup and cleanup.
    elapsed = record.get("elapsed_sec")
    if (
        elapsed is not None and record.get("attempt") == 1
        and record.get("status") == "verified" and not record.get("interrupted")
    ):
        lines.append(f"The experiment took {elapsed:.1f} seconds including setup and cleanup.")

    (folder / "EXPERIMENTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
