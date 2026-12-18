"""One Ray optimizer builds a benchmark locally and returns raw bytes and a score record."""

from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo.experiment import package_experiment
from adrevo.harbor import execute, write_job
from adrevo.tasks import build_optimization_task


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_optimization(
    initial: bytes,
    source: bytes | None,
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
        # Rebuild the trusted benchmark, then install the incumbent's /app
        # or the guidance for a fresh start. Only this slot sees its assigned
        # strategy in the task instructions.
        build_optimization_task(
            root / "task", initial, source,
            strategy=strategy, parent_score=metadata["parent_score"],
        )

        # Harbor lets the agent experiment locally, then runs the task's
        # verifier to judge the final submission on the common objective.
        write_job(root, settings)
        execute(root, stop, metadata)

        # The next race must be able to recover the code behind the score.
        # Leave score unset if the workspace or verifier checks failed.
        # read_result has already discarded nonfinite metrics.
        rewards = metadata.get("rewards") or {}
        if metadata.get("workspace_valid") and rewards.get(valid_key) == 1:
            score = rewards.get(score_key)
            if score is not None:
                metadata["score"] = float(score)
        # Preserve unsuccessful trials too. Their outputs can explain which
        # strategies were tried when the next planning round begins.
        return package_experiment(root, metadata), metadata
