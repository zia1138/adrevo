"""Consolidate optimizer knowledge without modifying any archived application.

The driver selects the race history. A Ray worker builds the Harbor task
from the current snapshot, even before a restart. The agent writes
/app/output/KNOWLEDGE.md. The driver validates the archived file before
replacing the incumbent's knowledge.
"""

from pathlib import Path
from typing import Literal

import ray
from loguru import logger

from adrevo import files, harbor, parallel
from adrevo.archive import Archive
from adrevo.history import build_history
from adrevo.records import JobMetadata


class InvalidDistillation(ValueError):
    """A validation failure whose message guides the next distiller attempt."""


# Driver orchestration

def distill(archive: Archive, scope: Literal["race", "history"]) -> None:
    """Consolidate the latest race or all completed races before any restart."""
    config = archive.config
    job_yaml_path = config.distiller_job_yaml_path
    job_yaml = job_yaml_path.read_bytes()
    # Every retry starts with the same evidence and original KNOWLEDGE.md.
    races = archive.race_history[-1:] if scope == "race" else archive.race_history
    history_tar = build_history(archive, races, include_diffs=True)
    previous_id = None
    feedback = None
    for attempt in range(1, config.distiller_attempts + 1):
        metadata = archive.create_metadata("distiller", job_yaml_path, attempt=attempt)
        metadata["races"] = [race["number"] for race in races]
        if previous_id is not None:
            metadata["retry_of"] = previous_id

        logger.info(
            "{} | distiller attempt {}/{} with {} | history races {}",
            metadata["id"], attempt, config.distiller_attempts, job_yaml_path.name,
            metadata["races"],
        )
        stop_signal = parallel.StopSignal.remote()
        job = run_distiller.remote(
            archive.incumbent_snapshot, history_tar, job_yaml=job_yaml, metadata=metadata,
            stop_signal=stop_signal, feedback=feedback,
        )
        results = parallel.collect_jobs([job], stop_signal)
        [record] = archive.save_jobs(results)
        # Preserve the failed job for inspection before surfacing execution errors.
        if record.get("status") == "worker_error":
            raise RuntimeError(f"{record['id']}: {record.get('error')}")
        previous_id = record["id"]

        # Archive even unusable attempts. Only a valid replacement changes the incumbent.
        try:
            knowledge = read_distiller(archive.job_path(previous_id), record)
        except InvalidDistillation as exc:
            feedback = str(exc)
            logger.warning("{} | {}", previous_id, feedback)
            continue
        archive.replace_knowledge(knowledge)
        archive.race_history[-1]["distillation_id"] = previous_id
        logger.info("{} | installed updated KNOWLEDGE.md", previous_id)
        return

    raise RuntimeError(
        f"Distiller exhausted {config.distiller_attempts} attempts. "
        f"Last job {previous_id}: {feedback}"
    )


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_distiller(
    snapshot: bytes, history_tar: bytes,
    *, job_yaml: bytes, metadata: JobMetadata, stop_signal, feedback: str | None,
) -> tuple[bytes, JobMetadata]:
    """Archive the full application. Only output/KNOWLEDGE.md can update the incumbent."""
    with files.temp_dir(prefix="adrevo-distill-") as root:
        # 1. Restore the snapshot and stage evidence for this attempt.
        build_distiller(root, snapshot, history_tar, job_yaml, feedback)

        # 2. Harbor writes root/jobs/ and records the trial paths and rewards.
        harbor.execute(root, metadata, stop_signal)

        # 3. Package the inputs and outputs before the driver validates the files.
        return harbor.package_job(root, metadata), metadata


# Harbor task and prompt

def build_distiller(
    root: Path, snapshot: bytes, history_tar: bytes, job_yaml: bytes, feedback: str | None,
) -> None:
    """Stage the selected evidence alongside the current code before any restart.

    Before Harbor, the worker restores the incumbent and adds history/ and
    an empty output/ to its private environment/app/. The distiller reads:

        /app/OBJECTIVE.md                   fixed optimization requirements
        /app/DISTILLER.md                   how to consolidate evidence
        /app/KNOWLEDGE.md                   current findings, if present
        /app/history/<job-id>/KNOWLEDGE.md  new notes, assignment and outcome
        /app/history/<job-id>/changes.diff  optional final implementation changes

    The driver reads the replacement from the archived job at
    jobs/<job>/<trial>/artifacts/app/output/KNOWLEDGE.md.
    """
    files.copy(source=snapshot, source_dir=Path("."), destination=root)
    app = root / "environment/app"
    files.copy(source=history_tar, source_dir=Path("."), destination=app / "history")
    (app / "output").mkdir()
    harbor.install_output_verifier(root)
    (root / "job.yaml").write_bytes(job_yaml)

    instruction = """You are the distiller. Follow /app/DISTILLER.md.

Read /app/OBJECTIVE.md for the fixed requirements. Inspect any existing code
and read /app/KNOWLEDGE.md if present. Do not implement changes or run the
evaluator. Treat the application and history as read-only evidence.

For each experiment in /app/history/, read KNOWLEDGE.md and any changes.diff.
Separate the assigned strategy from what the agent reports trying and what
survived in its final code. The diff compares that experiment's starting files
with its submission. It may be truncated. A missing diff means no comparison
is available. An empty change set cannot tell you what was tried and reverted.

Read each "Experiment outcome" for independent results. An experiment may
start without code or a verified score. If the starting score is unknown,
report any verified score as an absolute result. Never assume a starting
score of zero or claim a gain or regression without a measured comparison.

Keep local measurements separate from verified results. A timeout or early
stop without a score is inconclusive. If no solution passed the checks,
summarize what blocked verification and suggest the simplest next step
toward a valid implementation.

Write a complete, nonempty /app/output/KNOWLEDGE.md. Preserve useful prior
findings and remove repetition and obsolete advice. Explain what helped or
blocked progress, under which conditions, and why. Identify constraints and
costly dead ends. Recommend concrete next experiments, including what would
justify retrying a failed approach. Label hypotheses and cite the evidence.
Keep the objective and evaluation instructions in OBJECTIVE.md unchanged.
"""
    if feedback:
        instruction += f"""
## Correction required

The previous attempt failed validation. {feedback}
This attempt starts with an empty /app/output/ directory. Write the full
replacement to /app/output/KNOWLEDGE.md, leaving /app/KNOWLEDGE.md unchanged.
"""
    instruction += """
Before finishing, verify that /app/output/KNOWLEDGE.md exists and contains
nonblank UTF-8 Markdown.
"""
    (root / "instruction.md").write_text(instruction)


# Output interpretation

def read_distiller(job: Path, metadata: JobMetadata) -> str:
    """Read validated UTF-8 notes or explain why the next attempt is needed.

    The archived artifacts/app/KNOWLEDGE.md contains the prior notes. Only
    artifacts/app/output/KNOWLEDGE.md can replace them in the next snapshot.
    """
    if (metadata.get("rewards") or {}).get("reward") != 1:
        raise InvalidDistillation("The verifier did not report the required reward of 1.")
    if not metadata.get("app_artifacts_valid") or not metadata.get("trial_artifacts"):
        raise InvalidDistillation("No usable files were recovered from /app.")

    with files.temp_dir(prefix="adrevo-distiller-output-") as output:
        files.copy(
            source=job,
            source_dir=files.trial_artifacts(metadata) / "app/output",
            destination=output,
            include=("KNOWLEDGE.md",),
        )
        knowledge = output / "KNOWLEDGE.md"
        if not knowledge.is_file():
            raise InvalidDistillation("The output file KNOWLEDGE.md was missing.")
        try:
            text = knowledge.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidDistillation("KNOWLEDGE.md was not valid UTF-8.") from exc
        if not text.strip():
            raise InvalidDistillation("KNOWLEDGE.md was blank.")
        return text
