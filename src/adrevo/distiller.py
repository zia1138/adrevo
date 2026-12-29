"""Consolidate optimizer knowledge without modifying any archived application.

The driver selects the race history. A Ray worker builds the Harbor task
from the current snapshot, even before a restart. The agent writes
/app/output/KNOWLEDGE.md. The driver validates the archived file before
appending race findings or replacing the notes with a full history synthesis.
"""

from pathlib import Path
from typing import Literal

import ray
from loguru import logger

from adrevo import files, harbor, parallel
from adrevo.archive import Archive
from adrevo.history import build_history
from adrevo.records import JobMetadata


DistillationScope = Literal["race", "history"]
# The output verifier requires a nonempty file even when nothing new was learned.
NO_NEW_FINDINGS = "NO_NEW_FINDINGS"


class InvalidDistillation(ValueError):
    """A validation failure whose message guides the next distiller attempt."""


# Driver orchestration

def distill(archive: Archive, scope: DistillationScope) -> None:
    """Append latest findings or consolidate all knowledge before any restart."""
    config = archive.config
    job_yaml_path = config.distiller_job_yaml_path
    job_yaml = job_yaml_path.read_bytes()
    # Every retry starts with the same evidence and original KNOWLEDGE.md.
    races = archive.race_history[-1:] if scope == "race" else archive.race_history
    history_tar = build_history(archive, races)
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
            scope=scope, stop_signal=stop_signal, feedback=feedback,
        )
        results = parallel.collect_jobs([job], stop_signal)
        [record] = archive.save_jobs(results)
        # Preserve the failed job for inspection before surfacing execution errors.
        if record.get("status") == "worker_error":
            raise RuntimeError(f"{record['id']}: {record.get('error')}")
        previous_id = record["id"]

        # Archive even unusable attempts. Apply the output only after validation.
        try:
            knowledge = read_distiller(archive.job_path(previous_id), record, scope)
        except InvalidDistillation as exc:
            feedback = str(exc)
            logger.warning("{} | {}", previous_id, feedback)
            continue
        if knowledge is None:
            logger.info("{} | no new findings | kept KNOWLEDGE.md unchanged", previous_id)
        elif scope == "race":
            archive.append_knowledge(knowledge)
            logger.info("{} | appended race findings to KNOWLEDGE.md", previous_id)
        else:
            archive.replace_knowledge(knowledge)
            logger.info("{} | replaced KNOWLEDGE.md from full history", previous_id)
        archive.race_history[-1]["distillation_id"] = previous_id
        return

    raise RuntimeError(
        f"Distiller exhausted {config.distiller_attempts} attempts. "
        f"Last job {previous_id}: {feedback}"
    )


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_distiller(
    snapshot: bytes, history_tar: bytes,
    *, job_yaml: bytes, metadata: JobMetadata, scope: DistillationScope,
    stop_signal, feedback: str | None,
) -> tuple[bytes, JobMetadata]:
    """Archive the full application. Only output/KNOWLEDGE.md can update the incumbent."""
    with files.temp_dir(prefix="adrevo-distill-") as root:
        # 1. Restore the snapshot and stage evidence for this attempt.
        build_distiller(root, snapshot, history_tar, job_yaml, scope, feedback)

        # 2. Harbor writes root/jobs/ and records the trial paths and rewards.
        harbor.execute(root, metadata, stop_signal)

        # 3. Package the inputs and outputs before the driver validates the files.
        return harbor.package_job(root, metadata), metadata


# Harbor task and prompt

def build_distiller(
    root: Path, snapshot: bytes, history_tar: bytes, job_yaml: bytes,
    scope: DistillationScope, feedback: str | None,
) -> None:
    """Stage the selected evidence alongside the current code before any restart.

    Before Harbor, the worker restores the incumbent and adds history/ and
    an empty output/ to its private environment/app/. The distiller reads:

        /app/OBJECTIVE.md                   fixed optimization requirements
        /app/DISTILLER.md                   how to consolidate evidence
        /app/KNOWLEDGE.md                   current findings, if present
        /app/history/<job-id>/EXPERIMENTS.md  strategy, optional observations and outcome
        /app/history/<job-id>/CHANGES.diff  optional final implementation changes

    The driver reads the additions or replacement from the archived job at
    jobs/<job>/<trial>/artifacts/app/output/KNOWLEDGE.md.
    """
    files.copy(source=snapshot, source_dir=Path("."), destination=root)
    app = root / "environment/app"
    files.copy(source=history_tar, source_dir=Path("."), destination=app / "history")
    (app / "output").mkdir()
    harbor.install_output_verifier(root)
    (root / "job.yaml").write_bytes(job_yaml)

    instruction = """Write research notes for the next person or agent working on this problem.
Help them decide what to try, what to avoid and why.

Read /app/OBJECTIVE.md for the goal and constraints. Follow /app/DISTILLER.md
to decide which findings matter. Review the current code and existing notes
in /app/KNOWLEDGE.md if available. Leave these inputs and /app/history/
unchanged. Do not run the evaluator.

Each folder under /app/history/ describes one attempt to improve the solution.
Use the folder name as the experiment ID.

- Read EXPERIMENTS.md for the proposed approach, any observations recorded
  during the attempt, and the outcome of an independent evaluation.
- When available, CHANGES.diff shows how the submitted files differ from
  that attempt's starting files. It may be shortened and omits reverted edits.

Compare the proposal with the actual edits. A proposal alone does not show
what was tried. If observations are missing, use the edits and outcome.
Separate local measurements and hypotheses from independently verified results.
Without a verified starting score, report the score without claiming an
improvement or regression. An interrupted attempt without a score is inconclusive.
"""
    if scope == "race":
        instruction += f"""
## Add new findings

The folders contain only the latest attempts. Your output will be appended
to /app/KNOWLEDGE.md, creating it if needed. Write only new findings to
/app/output/KNOWLEDGE.md. Skip the title and anything already in the notes.
If nothing new was learned, write exactly {NO_NEW_FINDINGS} as the entire file.
"""
    else:
        instruction += """
## Rewrite the complete notes

The folders cover all previous attempts, which may have started from different
implementations. Write a complete document to /app/output/KNOWLEDGE.md.
It will replace /app/KNOWLEDGE.md. Preserve useful prior findings, merge
duplicates and correct outdated advice. Make the notes useful even to someone
starting a new implementation from scratch.
"""
    if feedback:
        instruction += f"""
## Correction required

The previous attempt failed validation. {feedback}
This attempt starts with an empty /app/output/ directory. Follow the output
instructions above and leave /app/KNOWLEDGE.md unchanged.
"""
    instruction += """
Before finishing, verify that /app/output/KNOWLEDGE.md exists and contains
nonblank UTF-8 Markdown.
"""
    (root / "instruction.md").write_text(instruction)


# Output interpretation

def read_distiller(job: Path, metadata: JobMetadata, scope: DistillationScope) -> str | None:
    """Read validated UTF-8 notes or explain why the next attempt is needed.

    Return None only for an explicit report of no new race findings.
    History distillation always requires a complete replacement document.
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
        if text.strip() == NO_NEW_FINDINGS:
            if scope == "history":
                raise InvalidDistillation("Write the complete notes, including useful prior findings.")
            return None
        return text
