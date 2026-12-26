"""One planner proposes the entire race's portfolio before optimizers start."""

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
    """Archive the planner before routing one Markdown strategy to each slot."""
    job_yaml_path = archive.config.planner_job_yaml_path
    metadata = archive.create_metadata("planner", job_yaml_path, tier)
    # Older findings travel in KNOWLEDGE.md. Include the last race's losing
    # attempts too, even if no new implementation was promoted.
    races = archive.race_history[-1:]
    metadata["races"] = [race["number"] for race in races]
    logger.info(
        "{} | planning for {} optimizers with {} | history races {}",
        metadata["id"], len(tier.job_yaml_paths()), job_yaml_path.name, metadata["races"],
    )
    history = build_history(archive, races)

    # Share only public capabilities. The worker index is also the filename stem.
    workers = [
        {"worker_id": slot, "job_yaml_name": path.name, **harbor.describe_agent(path.read_bytes())}
        for slot, path in enumerate(tier.job_yaml_paths())
    ]
    stop_signal = parallel.StopSignal.remote()
    job = run_planner.remote(
        archive.incumbent, history, job_yaml=job_yaml_path.read_bytes(),
        metadata=metadata, workers=workers, stop_signal=stop_signal,
    )
    [record] = archive.save_jobs(parallel.collect_jobs([job], stop_signal))
    strategies = read_planner(archive.job_path(record["id"]), record, len(workers))
    logger.info("{} | validated {} strategies", record["id"], len(strategies))
    return record["id"], strategies


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_planner(
    incumbent: bytes, history: bytes, *, job_yaml: bytes,
    metadata: JobMetadata, workers: list[dict], stop_signal,
) -> tuple[bytes, JobMetadata]:
    """Keep the whole job for replay, including any malformed portfolio."""
    with harbor.temp_dir(prefix="adrevo-planner-") as root:
        build_planner(root, incumbent, history, job_yaml, workers, metadata.get("parent_score"))
        # Harbor adds root/jobs/. execute fills metadata with the trial UUID,
        # reward and artifact path that read_planner uses to find output/0.md, etc.
        harbor.execute(root, metadata, stop_signal)
        return harbor.package_job(root, metadata), metadata


def build_planner(
    root: Path, incumbent: bytes, history: bytes, job_yaml: bytes,
    workers: list[dict], parent_score: float | None,
) -> None:
    """Build the planner job from the incumbent and the previous race's notes.

    The first copy restores the task at root/. The second places each job
    folder from the history tarball directly under environment/app/history/.

        Before Harbor, under root/environment/app/
            OBJECTIVE.md, PLANNER.md           fixed instructions
            KNOWLEDGE.md                       prior findings, if present
            history/<job-id>/KNOWLEDGE.md      prior results, if any
            output/                            empty

        After Harbor, under root/jobs/<job>/<trial>/artifacts/app/
            output/0.md, output/1.md, ...    one strategy per optimizer slot

    The original benchmark verifier remains in the snapshot. Only this
    temporary task gets the output verifier.
    """
    files.copy(source=incumbent, source_dir=Path("."), destination=root)
    app = root / "environment/app"
    files.copy(source=history, source_dir=Path("."), destination=app / "history")
    (app / "output").mkdir()
    harbor.install_output_verifier(root)
    (root / "job.yaml").write_bytes(job_yaml)

    target = (
        f"The verified starting score is {parent_score}."
        if parent_score is not None else "There is no verified starting score yet."
    )
    (root / "instruction.md").write_text(f"""You are the planner. Follow /app/PLANNER.md.

Read /app/OBJECTIVE.md for the goal and constraints.
Its implementation and evaluation instructions apply to optimizers only.
Inspect the implementation, /app/KNOWLEDGE.md if present, and any prior
race results in /app/history/. Treat these inputs as read-only evidence.
Do not implement changes or run the evaluator. {target}

Plan {len(workers)} complementary strategies for these optimizer slots:
{json.dumps(workers, indent=2)}

Write one nonempty Markdown file per worker to /app/output/<worker_id>.md,
using IDs 0 through {len(workers) - 1}. Each worker will see only its own strategy.
""")


def read_planner(job: Path, metadata: JobMetadata, count: int) -> list[str]:
    """Read strategies in slot order before spending any optimizer budget.

    For slot 0, the copy maps artifacts/app/output/0.md to <temp>/0.md.
    Other collected files stay in the archive. A missing or blank numbered
    file fails the whole portfolio before any optimizer is submitted.
    """
    if (metadata.get("rewards") or {}).get("reward") != 1:
        raise ValueError(f"Unverified planner output in {metadata['id']}")
    with TemporaryDirectory() as directory:
        output = Path(directory)
        files.copy(
            source=job,
            source_dir=files.trial_artifacts(metadata) / "app/output",
            destination=output,
            include=tuple(f"{slot}.md" for slot in range(count)),
        )
        strategies = []
        for slot in range(count):
            path = output / f"{slot}.md"
            text = path.read_text().strip() if path.is_file() else ""
            if not text:
                raise ValueError(f"Missing or blank {path.name} in {metadata['id']}")
            strategies.append(text)
        return strategies
