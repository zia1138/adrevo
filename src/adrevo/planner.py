"""Complete one strategy portfolio before launching any optimizers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import ray
from loguru import logger

from adrevo import files, harbor, parallel
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.history import build_history
from adrevo.records import JobMetadata


def plan(archive: Archive, tier: Tier) -> tuple[str, list[str]]:
    """Archive each attempt and ask for only the strategies still missing."""
    config = archive.config
    job_yaml_path = config.planner_job_yaml_path
    job_yaml = job_yaml_path.read_bytes()
    # Every attempt sees the same incumbent, recent evidence and worker slots.
    races = archive.race_history[-1:]
    history = build_history(archive, races)

    # Share only public capabilities. The worker index is also the filename stem.
    workers = [
        {"worker_id": slot, "job_yaml_name": path.name, **harbor.describe_agent(path.read_bytes())}
        for slot, path in enumerate(tier.job_yaml_paths())
    ]
    strategies: dict[int, str] = {}
    previous_id = None
    slots = range(len(workers))
    for attempt in range(1, config.planner_attempts + 1):
        metadata = archive.create_metadata("planner", job_yaml_path, tier)
        metadata["races"] = [race["number"] for race in races]
        metadata["planner_attempt"] = attempt
        if previous_id is not None:
            metadata["retry_of"] = previous_id

        logger.info(
            "{} | planner attempt {}/{} with {} | {} of {} strategies needed | history races {}",
            metadata["id"], attempt, config.planner_attempts, job_yaml_path.name,
            len(workers) - len(strategies), len(workers), metadata["races"],
        )
        stop_signal = parallel.StopSignal.remote()
        job = run_planner.remote(
            archive.incumbent, history, job_yaml=job_yaml, metadata=metadata,
            workers=workers, accepted=strategies, stop_signal=stop_signal,
        )
        [record] = archive.save_jobs(parallel.collect_jobs([job], stop_signal))
        previous_id = record["id"]

        # Preserve the first accepted strategy even if a retry edits or deletes it.
        available = read_planner(archive.job_path(previous_id), record, len(workers))
        for slot, strategy in available.items():
            strategies.setdefault(slot, strategy)
        if len(strategies) == len(workers):
            logger.info("{} | validated {} strategies", previous_id, len(strategies))
            return previous_id, [strategies[slot] for slot in slots]
        logger.warning("{} | accepted {} of {} strategies", previous_id, len(strategies), len(workers))

    missing = [f"{slot}.md" for slot in slots if slot not in strategies]
    raise RuntimeError(
        f"Planner exhausted {config.planner_attempts} attempts. "
        f"Last job {previous_id}, still missing: {', '.join(missing)}"
    )


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_planner(
    incumbent: bytes, history: bytes, *, job_yaml: bytes,
    metadata: JobMetadata, workers: list[dict], accepted: dict[int, str], stop_signal,
) -> tuple[bytes, JobMetadata]:
    """Keep the whole job for replay, including any malformed portfolio."""
    with harbor.temp_dir(prefix="adrevo-planner-") as root:
        build_planner(
            root, incumbent, history, job_yaml, workers, metadata.get("parent_score"),
            accepted, metadata.get("planner_attempt", 1),
        )
        # Harbor adds root/jobs/. execute fills metadata with the trial UUID,
        # reward and artifact path that read_planner uses to find output/0.md, etc.
        harbor.execute(root, metadata, stop_signal)
        return harbor.package_job(root, metadata), metadata


def build_planner(
    root: Path, incumbent: bytes, history: bytes, job_yaml: bytes,
    workers: list[dict], parent_score: float | None,
    accepted: dict[int, str], attempt: int,
) -> None:
    """Build the planner job from the incumbent and the previous race's notes.

    The first copy restores the task at root/. The second places each job
    folder from the history tarball directly under environment/app/history/.

        Before Harbor, under root/environment/app/
            OBJECTIVE.md, PLANNER.md           fixed instructions
            KNOWLEDGE.md                       prior findings, if present
            history/<job-id>/KNOWLEDGE.md      prior results, if any
            output/                            accepted files, empty on first attempt

        After Harbor, under root/jobs/<job>/<trial>/artifacts/app/
            output/0.md, output/1.md, ...    one strategy per optimizer slot

    The original benchmark verifier remains in the snapshot. Only this
    temporary task gets the output verifier.
    """
    files.copy(source=incumbent, source_dir=Path("."), destination=root)
    app = root / "environment/app"
    files.copy(source=history, source_dir=Path("."), destination=app / "history")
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
    instruction = f"""You are the planner. Follow /app/PLANNER.md.

Read /app/OBJECTIVE.md for the goal and constraints.
Its implementation and evaluation instructions apply to optimizers only.
Inspect the implementation, /app/KNOWLEDGE.md if present, and any prior
race results in /app/history/. Treat these inputs as read-only evidence.
Do not implement changes or run the evaluator. {target}

Plan {len(workers)} complementary strategies for these optimizer slots:
{json.dumps(workers, indent=2)}

Write a Markdown strategy to /app/output/<worker_id>.md for each worker
without one, using IDs 0 through {len(workers) - 1}. Each worker sees only its own strategy.
"""
    if attempt > 1:
        present = [f"{slot}.md" for slot in sorted(accepted)]
        missing = [f"{slot}.md" for slot in range(len(workers)) if slot not in accepted]
        instruction += f"""
## Correction required (attempt {attempt})

The previous portfolio was incomplete. In /app/output/:
- Already accepted: {", ".join(present) or "none"}
- Missing or blank: {", ".join(missing)}

Read and preserve all accepted files. Write only the missing or blank files,
choosing strategies that complement the existing ones.
"""
    instruction += f"""
Before finishing, check that /app/output/ contains all {len(workers)} required
numbered Markdown files and that each contains a nonblank strategy.
"""
    (root / "instruction.md").write_text(instruction)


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
    with TemporaryDirectory() as directory:
        output = Path(directory)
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
