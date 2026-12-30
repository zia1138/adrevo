"""Run one optimizer slot on a Ray worker and return its final job and score.

The Dockerfile installs environment/app/ at /app in the Harbor container.
The worker starts from a snapshot with any distilled KNOWLEDGE.md and
adds the strategy and available incumbent and global best scores to the prompt.
The race driver in race.py submits workers and selects the winner.

Harbor collects /app and runs the original verifier. Only a nonempty
application with a passing validity metric and finite score can seed a race.
"""

from pathlib import Path

import ray
from loguru import logger

from adrevo import files, harbor, parallel
from adrevo.records import JobMetadata


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_optimizer(
    snapshot: bytes,
    *,
    job_yaml: bytes,
    metadata: JobMetadata,
    strategy: str,
    stop_signal,
    max_attempts: int,
) -> tuple[bytes, JobMetadata]:
    """Run one slot in one Ray task and archive only its final Harbor attempt.

    Each retry starts with the original assignment and a clean task directory.
    The driver sees one score reference throughout the race, including retries.
    """
    attempt = 1
    while True:
        # Harbor mutates the record in place. Carry only the driver's inputs
        # forward so earlier errors and trial paths cannot leak into the archive.
        record = metadata.copy()
        record["strategy"] = strategy
        record["attempt"] = attempt
        with files.temp_dir(prefix="adrevo-optimize-") as root:
            # 1. Restore the same snapshot and strategy on every attempt.
            build_optimizer(
                root, snapshot, job_yaml,
                strategy=strategy, parent_score=record.get("parent_score"),
                global_best_score=record.get("global_best_score"),
            )

            # 2. Harbor writes root/jobs/. Score the collected app before packaging.
            harbor.execute(root, record, stop_signal)
            record["score"] = read_optimizer(record)

            # 3. Package only the final attempt, including any interrupted output.
            if (
                attempt >= max_attempts
                or not retryable_optimizer_error(record)
                or parallel.stop_requested(stop_signal)
            ):
                return harbor.package_job(root, record), record

            # Leaving the temporary directory discards this failed attempt.
            logger.warning(
                "{} | {} on attempt {} | retrying optimizer ({}/{})",
                record["id"], record.get("status"), attempt, attempt + 1, max_attempts,
            )
            attempt += 1


# Harbor task and prompt

def build_optimizer(
    root: Path, snapshot: bytes, job_yaml: bytes, *,
    strategy: str, parent_score: float | None, global_best_score: float | None,
) -> None:
    """Build the scored task. The Dockerfile installs environment/app/ at /app.

    Before Harbor, the worker copies the incumbent into an empty root and
    adds job.yaml and instruction.md. No history or output folder is staged.

    Worker root/
        job.yaml             job selected by this tier for this slot
        instruction.md       optimizer role, strategy and available scores
        task.toml            original benchmark configuration
        environment/
            Dockerfile       original build instructions
            app/             code, instructions and optional knowledge
        tests/               original trusted verifier
        solution/            original reference solution, when present

    If present, compare the starting environment/app/main.py with the submitted
    jobs/<job>/<trial>/artifacts/app/main.py. All optimizers retain their
    own collected files. Only promotion copies them into a new snapshot.
    """
    # Only the optimizer keeps the original scoring verifier.
    files.copy(source=snapshot, source_dir=Path("."), destination=root)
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
    (root / "instruction.md").write_text(f"""Read /app/OBJECTIVE.md first. Follow its constraints, evaluation procedure,
stopping criterion and submission requirements. Create an implementation
if none exists. {target}

Read /app/KNOWLEDGE.md if present. Use prior findings to guide your work.

## Suggested strategy

{strategy}

Use this strategy as a starting point. Adapt it as you learn.
OBJECTIVE.md takes precedence if the strategy conflicts with it.

## Guide the next experiment

Record useful findings in /app/OBSERVATIONS.md as you work. Create it when
you have something to report. Append discoveries promptly in case your work
is interrupted, especially intermediate results that the final code will omit.

- What did you change? Include the settings or conditions that mattered.
- What worked or failed? Compare local measurements with the starting
  result when available. Mark inconclusive attempts as such.
- What constraints, bottlenecks or trade-offs did you discover? Explain
  when they apply and what evidence revealed them.
- What should the next agent try or avoid, and why? Label hypotheses
  separately from observations.

Leave the evaluator, scoring rules, OBJECTIVE.md, PLANNER.md, DISTILLER.md,
KNOWLEDGE.md, history/ and output/ unchanged.
""")


# Output interpretation

def read_optimizer(metadata: JobMetadata) -> float | None:
    """Rank a collected application only when the verifier reports valid=1."""
    rewards = metadata.get("rewards") or {}
    if not metadata.get("app_artifacts_valid") or rewards.get("valid") != 1:
        return None
    # Harbor result parsing has already discarded nonfinite metrics.
    return rewards.get("reward")


def retryable_optimizer_error(job: JobMetadata) -> bool:
    """Retry execution errors only. A verified rejection is useful evidence."""
    if job.get("interrupted"):
        return False
    status = job.get("status")
    if status == "unverified":
        return job.get("retryable_error", False)
    return status in ("worker_error", "missing_result", "invalid_result")
