"""Plan one strategy per optimizer slot before the race starts.

The driver sends job filenames in slot order to a Ray worker. The worker
builds a Harbor task whose agent writes /app/output/<worker_id>.md. The
driver reads those files from the archived job and retries incomplete plans.
"""

from pathlib import Path

import ray
from loguru import logger

from adrevo import files, harbor, parallel
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.history import build_history
from adrevo.records import JobMetadata


# Driver orchestration

def plan(archive: Archive, tier: Tier) -> tuple[str, list[str]]:
    """Archive each attempt and ask for only the strategies still missing."""
    config = archive.config
    job_yaml_path = config.planner_job_yaml_path
    job_yaml = job_yaml_path.read_bytes()
    # Every attempt sees the same incumbent, recent evidence and worker slots.
    races = archive.race_history[-1:]
    history_tar = build_history(archive, races)

    # Repeated filenames represent separate slots. The index determines the
    # strategy filename and matches the submission order in race.py.
    job_names = [path.name for path in tier.job_yaml_paths()]
    strategies: dict[int, str] = {}
    previous_id = None
    slots = range(len(job_names))
    for attempt in range(1, config.planner_attempts + 1):
        metadata = archive.create_metadata("planner", job_yaml_path, tier, attempt=attempt)
        metadata["races"] = [race["number"] for race in races]
        if previous_id is not None:
            metadata["retry_of"] = previous_id

        logger.info(
            "{} | planner attempt {}/{} with {} | {} of {} strategies needed | history races {}",
            metadata["id"], attempt, config.planner_attempts, job_yaml_path.name,
            len(job_names) - len(strategies), len(job_names), metadata["races"],
        )
        stop_signal = parallel.StopSignal.remote()
        job = run_planner.remote(
            archive.incumbent_snapshot, history_tar, job_yaml=job_yaml, metadata=metadata,
            job_names=job_names, accepted=strategies, stop_signal=stop_signal,
        )
        results = parallel.collect_jobs([job], stop_signal)
        [record] = archive.save_jobs(results)
        # Preserve the failed job for inspection before surfacing execution errors.
        if record.get("status") == "worker_error":
            raise RuntimeError(f"{record['id']}: {record.get('error')}")
        previous_id = record["id"]

        # Preserve the first accepted strategy even if a retry edits or deletes it.
        available = read_planner(archive.job_path(previous_id), record, len(job_names))
        for slot, strategy in available.items():
            strategies.setdefault(slot, strategy)
        if len(strategies) == len(job_names):
            logger.info("{} | validated {} strategies", previous_id, len(strategies))
            return previous_id, [strategies[slot] for slot in slots]
        logger.warning("{} | accepted {} of {} strategies", previous_id, len(strategies), len(job_names))

    missing = [f"{slot}.md" for slot in slots if slot not in strategies]
    raise RuntimeError(
        f"Planner exhausted {config.planner_attempts} attempts. "
        f"Last job {previous_id}, still missing: {', '.join(missing)}"
    )


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_planner(
    snapshot: bytes, history_tar: bytes, *, job_yaml: bytes,
    metadata: JobMetadata, job_names: list[str], accepted: dict[int, str], stop_signal,
) -> tuple[bytes, JobMetadata]:
    """Keep the whole job for replay, including any malformed portfolio."""
    with files.temp_dir(prefix="adrevo-planner-") as root:
        # 1. Restore the snapshot and stage evidence for this attempt.
        build_planner(
            root, snapshot, history_tar, job_yaml,
            job_names=job_names, parent_score=metadata.get("parent_score"),
            global_best_score=metadata.get("global_best_score"),
            accepted=accepted, attempt=metadata["attempt"],
        )

        # 2. Harbor writes root/jobs/ and records the trial paths and rewards.
        harbor.execute(root, metadata, stop_signal)

        # 3. Package the inputs and outputs before the driver validates the files.
        return harbor.package_job(root, metadata), metadata


# Harbor task and prompt

def build_planner(
    root: Path, snapshot: bytes, history_tar: bytes, job_yaml: bytes, *,
    job_names: list[str], parent_score: float | None, global_best_score: float | None,
    accepted: dict[int, str], attempt: int,
) -> None:
    """Build the planner job from the incumbent and the previous race's evidence.

    The first copy restores the task at root/. The second places each job
    folder from the history tarball directly under environment/app/history/.

        Before Harbor, under root/environment/app/
            OBJECTIVE.md, PLANNER.md           fixed instructions
            KNOWLEDGE.md                       prior findings, if present
            history/<job-id>/EXPERIMENTS.md      strategy, optional observations and outcome
            history/<job-id>/CHANGES.diff      final code changes, when available
            output/                            accepted files, empty on first attempt

        After Harbor, under root/jobs/<job>/<trial>/artifacts/app/
            output/0.md, output/1.md, ...    one strategy per optimizer slot

    The original benchmark verifier remains in the snapshot. Only this
    temporary task gets the output verifier.
    """
    files.copy(source=snapshot, source_dir=Path("."), destination=root)
    app = root / "environment/app"
    files.copy(source=history_tar, source_dir=Path("."), destination=app / "history")
    output = app / "output"
    output.mkdir()
    for slot, strategy in accepted.items():
        (output / f"{slot}.md").write_text(strategy)

    harbor.install_output_verifier(root)
    (root / "job.yaml").write_bytes(job_yaml)

    target = (
        f"The verified starting score is {parent_score}."
        if parent_score is not None else "There is no verified starting score yet."
    )
    if global_best_score is not None:
        target += (
            f" The global best score is {global_best_score}, the highest verified score"
            " across all previous experiments. Use it as a benchmark and aim to surpass it."
        )
    assignments = "\n".join(f"- Worker {slot}: {name}" for slot, name in enumerate(job_names))
    instruction = f"""You are the planner. Choose one distinct experiment per worker.
Follow /app/PLANNER.md for how to choose and describe each strategy.

Read /app/OBJECTIVE.md for the goal and constraints. Inspect any existing
implementation and /app/KNOWLEDGE.md if present. If there is no implementation,
propose approaches for building one from scratch. {target}

Read EXPERIMENTS.md in each /app/history/ subdirectory. Compare the assigned
strategy and any observations with the final edits in CHANGES.diff when available.
If observations are missing, use the diff and outcome as evidence. The assigned
strategy alone cannot establish what the optimizer tried.
Use the independent outcome to identify promising directions and avoid repeating
unsuccessful approaches. Diffs may be truncated and omit reverted work.
An interruption without a verified score leaves the hypothesis open.

## Workers

{assignments}

## Output

Write one nonempty Markdown strategy to /app/output/<worker_id>.md for each
worker without a strategy, using IDs 0 through {len(job_names) - 1}. Each worker
sees only its own strategy. Make each one self-contained and give every worker
a different hypothesis or technique, even when workers use the same model.

Treat the application and history as read-only. Do not run the evaluator.
"""
    if attempt > 1:
        present = [f"{slot}.md" for slot in sorted(accepted)]
        missing = [f"{slot}.md" for slot in range(len(job_names)) if slot not in accepted]
        instruction += f"""
## Correction required (attempt {attempt})

The previous portfolio was incomplete. In /app/output/:
- Already accepted: {", ".join(present) or "none"}
- Missing or blank: {", ".join(missing)}

Read and preserve all accepted files. Write only the missing or blank files,
giving each a distinct approach that differs from every accepted strategy
and every other new strategy.
"""
    instruction += f"""
Before finishing, check that /app/output/ contains all {len(job_names)} required
numbered Markdown files and that each contains a nonblank strategy.
Compare the core ideas across all files. Revise any new strategy that duplicates
another experiment, even if the wording or random seed differs.
"""
    (root / "instruction.md").write_text(instruction)


# Output interpretation

def read_planner(job: Path, metadata: JobMetadata, count: int) -> dict[int, str]:
    """Return usable strategies by slot. plan() owns the retry limit.

    The output verifier reports zero for an empty directory and one for any
    nonempty file, even an unrelated file. Inspect the numbered files ourselves.
    Without verification or collected artifacts, this attempt adds no strategies.
    """
    reward = (metadata.get("rewards") or {}).get("reward")
    if reward != 1:
        logger.warning("{} | expected planner reward 1, received {!r}", metadata["id"], reward)
        return {}
    if not metadata.get("app_artifacts_valid") or not metadata.get("trial_artifacts"):
        logger.warning("{} | missing planner artifacts", metadata["id"])
        return {}
    with files.temp_dir(prefix="adrevo-planner-output-") as output:
        files.copy(
            source=job,
            source_dir=files.trial_artifacts(metadata) / "app/output",
            destination=output,
            include=tuple(f"{slot}.md" for slot in range(count)),
        )
        strategies = {}
        for slot in range(count):
            path = output / f"{slot}.md"
            if path.is_file():
                try:
                    text = path.read_text(encoding="utf-8").strip()
                except UnicodeDecodeError:
                    logger.warning("{} | invalid UTF-8 in {}", metadata["id"], path.name)
                    continue
                if text:
                    strategies[slot] = text
        return strategies
