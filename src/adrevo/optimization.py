"""Optimize the benchmark and score the collected implementation.

The original Dockerfile installs environment/app/ at /app. The worker starts
from a task snapshot that already includes any distilled AGENTS.md. The
prompt includes the assigned strategy and any verified starting score.

Harbor collects /app and runs the original verifier. Only a nonempty
workspace with a passing validity metric and finite score can seed a race.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo import harbor
from adrevo.experiment import extract_task, package_experiment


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
    extract_task(snapshot, root)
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
""")


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_optimization(
    snapshot: bytes,
    *,
    settings: dict,
    metadata: dict,
    strategy: str,
    score_key: str,
    valid_key: str,
    stop,
) -> tuple[bytes, dict]:
    """Only a verified implementation with a collected workspace can seed a race."""
    with TemporaryDirectory(prefix="adrevo-optimize-") as directory:
        root = Path(directory).resolve()
        # Every worker sees the same code and guidance but its own strategy.
        build_optimization(
            root, snapshot,
            strategy=strategy, parent_score=metadata["parent_score"],
        )

        # Harbor lets the agent experiment locally, then runs the task's
        # verifier to judge the final submission on the common objective.
        harbor.write_job(root, settings)
        harbor.execute(root, stop, metadata)

        # Preserve unsuccessful trials too, so later planners can learn from them.
        metadata["score"] = read_optimization(metadata, score_key, valid_key)
        return package_experiment(root, metadata), metadata


def read_optimization(metadata: dict, score_key: str, valid_key: str) -> float | None:
    """Return the verified score only when the implementation can be restored."""
    rewards = metadata.get("rewards") or {}
    if not metadata.get("workspace_valid") or rewards.get(valid_key) != 1:
        return None
    # Harbor result parsing has already discarded nonfinite metrics.
    score = rewards.get(score_key)
    return float(score) if score is not None else None
