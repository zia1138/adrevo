"""Build temporary evidence from archived optimizer jobs on the driver.

Both roles get each experiment's new notes, assignment and outcome. Only the
distiller gets the implementation diff. Neither role receives full job logs.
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


def build_history(
    archive: Archive, races: list[RaceSummary], *, include_diffs: bool = False,
) -> bytes:
    """Pack <job-id>/KNOWLEDGE.md and optional changes.diff for /app/history/.

    Compare each submission with its own starting point, even across restarts.
    Spend the diff budget on recent races first. Every job still gets a summary.
    """
    remaining = MAX_HISTORY_DIFF_BYTES if include_diffs else 0
    with files.temp_dir(prefix="adrevo-history-") as root:
        history = root / "history"
        history.mkdir()
        excludes: list[str] = []
        if include_diffs:
            # Ignore files omitted by collection rather than reporting deletions.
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
                if record.get("trial_artifacts"):
                    limit = min(remaining, MAX_JOB_DIFF_BYTES)
                    remaining -= compare_submission(
                        archive.job_path(job_id), record, folder, excludes, limit,
                    )
                # Even an interrupted job has an assignment and a known outcome.
                append_experiment_context(folder, record, race)
        return files.pack(history)


def compare_submission(
    job: Path, record: JobMetadata, folder: Path, excludes: list[str], limit: int,
) -> int:
    """Stage both sides privately. Only new notes and the patch enter history."""
    compare_code = limit > 0 and record.get("app_artifacts_valid", False)
    include = None if compare_code else files.KNOWLEDGE_PATHS
    with files.temp_dir(prefix="adrevo-compare-") as work:
        files.copy(
            source=job, source_dir=Path("environment/app"),
            destination=work / "before", include=include,
        )
        files.copy(
            source=job, source_dir=files.trial_artifacts(record) / "app",
            destination=work / "after", include=include,
        )
        write_new_notes(work / "before", work / "after", folder)
        if compare_code:
            return write_changes(work, folder, excludes, limit)
        return 0


def write_new_notes(before: Path, after: Path, folder: Path) -> None:
    """Remove inherited text only when the whole original remains a prefix."""
    original = before / "KNOWLEDGE.md"
    submitted = after / "KNOWLEDGE.md"
    if not submitted.is_file():
        return
    prior = original.read_text(errors="replace") if original.is_file() else ""
    final = submitted.read_text(errors="replace")
    if not final.strip():
        return
    if final.startswith(prior):
        notes = final.removeprefix(prior).strip()
        if not notes:
            notes = "No new observations were recorded."
    else:
        notes = "The notes were rewritten and may include earlier findings.\n\n" + final
    (folder / "KNOWLEDGE.md").write_text(notes, encoding="utf-8")


def write_changes(work: Path, folder: Path, excludes: list[str], limit: int) -> int:
    """Compare disposable before/ and after/ trees. Return the diff bytes used."""
    patterns = list(DIFF_EXCLUDES)
    patterns.extend(pattern for pattern in excludes if Path(pattern).parts)
    for app in (work / "before", work / "after"):
        for name in (*files.INSTRUCTION_PATHS, *files.KNOWLEDGE_PATHS, "history", "output"):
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
    (folder / "changes.diff").write_bytes(patch)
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


def append_experiment_context(folder: Path, record: JobMetadata, race: RaceSummary) -> None:
    """Keep the proposed strategy separate from the evidence supplied by adrevo."""
    lines = []
    if strategy := record.get("strategy"):
        lines.extend(["## Assigned strategy", "", strategy, ""])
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

    knowledge = folder / "KNOWLEDGE.md"
    notes = knowledge.read_text(errors="replace") if knowledge.exists() else ""
    if notes:
        lines[:0] = [notes, "", "---", ""]
    knowledge.write_text("\n".join(lines) + "\n", encoding="utf-8")
