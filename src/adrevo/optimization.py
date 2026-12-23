"""Optimize the benchmark and score the collected implementation.

The original Dockerfile installs environment/app/ at /app. The worker starts
from a task snapshot that already includes any distilled AGENTS.md. The
prompt includes the assigned strategy and any verified starting score.

Harbor collects /app and runs the original verifier. Only a nonempty
workspace with a passing validity metric and finite score can seed a race.
"""

from pathlib import Path

import ray

from adrevo import harbor, tarball
from adrevo.records import TrialMetadata


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_optimization(
    snapshot: bytes,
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
            root, snapshot,
            strategy=strategy, parent_score=metadata.get("parent_score"),
        )

        # Harbor lets the agent experiment locally, then runs the task's
        # verifier to judge the final submission on the common objective.
        harbor.write_optimization_job(root, settings)
        harbor.execute_race_trial(root, metadata, stop)

        # Preserve unsuccessful trials too, so later planners can learn from them.
        metadata["score"] = read_optimization(metadata)
        return tarball.package_trial(root, metadata), metadata


def build_optimization(
    root: Path, snapshot: bytes, *,
    strategy: str, parent_score: float | None,
) -> None:
    """Build the scored task. The Dockerfile installs environment/app/ at /app.

    Worker root/
        instruction.md       original objective, strategy and starting score
        task.toml            original benchmark configuration
        environment/
            Dockerfile       original build instructions
            app/             winning workspace or starter with optional AGENTS.md
        tests/               original trusted verifier
        solution/            original reference solution, when present
    """
    tarball.extract_task(snapshot, root)
    instruction = root / "instruction.md"
    target = (
        f"The verified starting score is {parent_score}."
        if parent_score is not None else "Start fresh."
    )
    instruction.write_text(instruction.read_text() + f"""

## Coordinated initial strategy

{strategy}

{target} Read AGENTS.md if present and optimize the original objective autonomously.
Run the local evaluator repeatedly, profile, experiment and change direction
when useful. The strategy is a starting hypothesis. Keep the evaluation criteria
fixed and submit your best locally valid implementation. Harbor will independently
validate and score the final submission.

Maintain /app/AGENTS.md as you work. Create it if missing. Record experiments,
observed results, constraints, failed approaches and promising next steps.
Explain when a finding applies and distinguish measurements from hypotheses.
Keep useful inherited guidance concise so the next worker can act on it.
""")


def read_optimization(metadata: TrialMetadata) -> float | None:
    """Rank a collected workspace only when the verifier reports valid=1."""
    rewards = metadata.get("rewards") or {}
    if not metadata.get("workspace_valid") or rewards.get("valid") != 1:
        return None
    # Harbor result parsing has already discarded nonfinite metrics.
    return rewards.get("reward")
