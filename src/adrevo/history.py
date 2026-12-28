"""Build history on the driver from archived optimizer jobs.

The driver sends the packed notes to a Ray worker. The worker stages them
under environment/app/history/ for the Harbor agent to read at /app/history/.
"""

import shutil
from pathlib import Path

from adrevo import files
from adrevo.archive import Archive
from adrevo.records import JobMetadata, RaceSummary


def build_history(archive: Archive, races: list[RaceSummary]) -> bytes:
    """Pack one annotated knowledge directory per optimizer in the selected races.

    Follow one optimizer's notes from the archived job into the next task:

        Inside the source job    jobs/<job>/<trial>/artifacts/app/KNOWLEDGE.md
        In the history tarball   <adrevo-job-id>/KNOWLEDGE.md
        In the next container    /app/history/<adrevo-job-id>/KNOWLEDGE.md

    The driver appends the assignment and outcome to the temporary copy
    before packing it. The planner or distiller adds the history/ prefix
    when building its task. The optimizer's code and logs stay in its job.
    """
    with files.temp_dir(prefix="adrevo-history-") as root:
        for race in races:
            for job_id in race["optimizer_ids"]:
                record = archive.job_history[job_id]
                folder = root / job_id
                folder.mkdir()
                if record.get("trial_artifacts"):
                    # environment/app/KNOWLEDGE.md would give us the notes the
                    # optimizer started with. We want its final observations.
                    files.copy(
                        source=archive.job_path(job_id),
                        source_dir=files.trial_artifacts(record) / "app",
                        destination=folder,
                        include=files.KNOWLEDGE_PATHS,
                    )
                # Even an interrupted job with no collected files has a known
                # assignment and status. Never write back to the original job.
                append_verified_outcome(folder, record)
        return files.pack(root)


def append_verified_outcome(folder: Path, record: JobMetadata) -> None:
    """Ground worker observations in the driver's measurements for this job.

    Compare each submission with its own starting point. Multiple workers can
    improve in one race, although only one implementation is promoted.
    """
    parent = record.get("parent_score")
    score = record["score"]
    rewards = record.get("rewards") or {}
    valid = rewards.get("valid")
    status: str = record.get("status", "incomplete")
    # Cancellation can race with verification. Keep any completed measurement.
    if record.get("interrupted") and status != "interrupted":
        status += " (interrupted)"

    # Put untrusted strategy text before the final, driver-written measurements.
    lines = []
    if strategy := record.get("strategy"):
        lines.extend(["## Assigned strategy", "", strategy, ""])
    validity = "unknown"
    if valid is not None:
        validity = "yes" if valid == 1 else "no"
    lines.extend([
        "## Verified outcome",
        "",
        f"- Job: {record['id']}",
        f"- Race: {record['race']}",
        f"- Tier: {record['tier']}",
        f"- Starting score: {parent if parent is not None else 'fresh start'}",
        f"- Status: {status}",
        f"- Valid: {validity}",
        f"- Verified score: {score if score is not None else 'unavailable'}",
    ])
    if score is not None:
        lines.append(f"- Improved: {'yes' if parent is None or score > parent else 'no'}")
    elif valid == 1 and not record.get("app_artifacts_valid"):
        lines.append("- No usable /app artifacts were collected.")

    knowledge = folder / "KNOWLEDGE.md"
    if knowledge.is_dir():
        # A malformed submission must not prevent learning from the other workers.
        shutil.rmtree(knowledge)
    notes = knowledge.read_text(errors="replace") if knowledge.exists() else ""
    if notes:
        lines[:0] = [notes, "", "---", ""]
    knowledge.write_text("\n".join(lines) + "\n", encoding="utf-8")
