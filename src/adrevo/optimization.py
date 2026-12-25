"""Optimize the benchmark and score the collected implementation.

The original Dockerfile installs environment/app/ at /app. The worker starts
from a task snapshot that already includes any distilled AGENTS.md. The
prompt includes the assigned strategy and any verified starting score.
The race driver in race.py submits workers and selects the winner.

Harbor collects /app and runs the original verifier. Only a nonempty
workspace with a passing validity metric and finite score can seed a race.
"""

from pathlib import Path

import ray

from adrevo import harbor, parallel, snapshot, tarball
from adrevo.records import TrialMetadata


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_optimization(
    incumbent: bytes,
    *,
    settings: dict,
    metadata: TrialMetadata,
    strategy: str,
    stop,
) -> tuple[bytes, TrialMetadata]:
    """Only a verified implementation with a collected workspace can seed a race."""
    # Retain the assigned text even if the worker stops before writing a notebook.
    metadata["strategy"] = strategy
    with harbor.temp_dir(prefix="adrevo-optimize-") as root:
        # Every worker sees the same code and guidance but its own strategy.
        build_optimization(
            root, incumbent,
            strategy=strategy, parent_score=metadata.get("parent_score"),
        )

        # Harbor lets the agent experiment locally, then runs the task's
        # verifier to judge the final submission on the common objective.
        harbor.write_optimization_job(root, settings)
        harbor.execute_race_trial(
            root, metadata, stop_requested=lambda: parallel.cancellation_requested(stop),
        )

        # Preserve unsuccessful trials too, so later planners can learn from them.
        metadata["score"] = read_optimization(metadata)
        return tarball.package_trial(root, metadata), metadata


# Harbor task and prompt

def build_optimization(
    root: Path, incumbent: bytes, *,
    strategy: str, parent_score: float | None,
) -> None:
    """Build the scored task. The Dockerfile installs environment/app/ at /app.

    Worker root/
        instruction.md       optimizer role, strategy and starting score
        task.toml            original benchmark configuration
        environment/
            Dockerfile       original build instructions
            app/             incumbent code and project guide
        tests/               original trusted verifier
        solution/            original reference solution, when present
    """
    snapshot.extract_task(incumbent, root)
    # The source instruction is for standalone Harbor runs. Give this worker
    # one role and let the workspace define the project-specific procedures.
    target = (
        f"The verified starting score is {parent_score}."
        if parent_score is not None else "There is no verified starting score yet."
    )
    (root / "instruction.md").write_text(f"""Improve the implementation in /app.

Read /app/AGENTS.md first. Follow its objective, constraints, evaluation
procedure, stopping criterion and submission requirements. Use its accumulated
findings to guide your experiments. {target}

## Suggested strategy

{strategy}

## Experiment and submit

Treat the strategy as a starting hypothesis. Adapt or abandon it as evidence
warrants. Measure the baseline, evaluate changes locally and retain your best
valid implementation. Stop experimenting as soon as the project's stopping
criterion is met, even if the suggested strategy has more steps. Keep the
evaluation criteria fixed. Harbor independently verifies the submission.

Maintain /app/AGENTS.md as you work. Preserve the project definition, including
constraints, evaluation steps, stopping criterion and submission requirements.
Update the research notes with measured results, unsuccessful approaches,
limitations and promising next steps. Distinguish observations from hypotheses
and keep the guide concise.
""")


# Output interpretation

def read_optimization(metadata: TrialMetadata) -> float | None:
    """Rank a collected workspace only when the verifier reports valid=1."""
    rewards = metadata.get("rewards") or {}
    if not metadata.get("workspace_valid") or rewards.get("valid") != 1:
        return None
    # Harbor result parsing has already discarded nonfinite metrics.
    return rewards.get("reward")
