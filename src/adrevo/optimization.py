"""One Ray optimizer builds a benchmark locally and returns raw bytes and a score record."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo.experiment import package_experiment, restore_task, workspace_artifacts
from adrevo.harbor import execute, write_job


@dataclass(frozen=True)
class OptimizationRequest:
    """Only small settings travel in this object. Tarballs are top-level Ray arguments."""

    metadata: dict
    settings: dict
    strategy: str
    score_key: str
    valid_key: str


def prepare_optimization(task: Path, request: OptimizationRequest) -> None:
    """Customize the worker's instructions and preserve the original verifier."""
    score = request.metadata["parent_score"]
    instruction = task / "instruction.md"
    target = f"The verified starting score is {score}." if score is not None else "Start fresh."
    instruction.write_text(instruction.read_text() + f"""

## Coordinated initial strategy

{request.strategy}

{target} Read AGENTS.md if present and optimize the original objective autonomously.
Run the local evaluator repeatedly, profile, experiment and change direction
when useful. The strategy is a starting hypothesis. Keep the evaluation criteria
fixed and submit your best locally valid implementation. Harbor will independently
validate and score the final submission.
""")
    settings = request.settings
    artifacts = settings.setdefault("artifacts", [])
    artifacts.extend(workspace_artifacts(task, artifacts))


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_optimization(
    initial: bytes, source: bytes | None, request: OptimizationRequest, stop,
) -> tuple[bytes, dict]:
    """Only a verified implementation with a collected workspace can seed a race."""
    with TemporaryDirectory(prefix="adrevo-optimize-") as directory:
        root = Path(directory).resolve()
        restore_task(root / "task", initial, source)
        prepare_optimization(root / "task", request)
        write_job(root, request.settings)
        metadata = request.metadata
        execute(root, stop, metadata)

        # read_result has already discarded nonfinite metrics.
        rewards = metadata.get("rewards") or {}
        if metadata.get("workspace_valid") and rewards.get(request.valid_key) == 1:
            score = rewards.get(request.score_key)
            if score is not None:
                metadata["score"] = float(score)
        return package_experiment(root, metadata), metadata
