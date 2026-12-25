"""Consolidate optimizer knowledge without modifying any archived application.

Both scopes use the same Harbor task. Only the set of notebooks changes.
The incumbent supplies the current code, even when a restart will follow.
"""

from pathlib import Path
from typing import Literal

import ray

from adrevo import files, harbor, parallel
from adrevo.archive import Archive
from adrevo.history import build_history
from adrevo.records import JobMetadata


# Driver orchestration

def distill(archive: Archive, scope: Literal["race", "history"]) -> None:
    """Consolidate the latest race or all completed races before any restart."""
    job_yaml_path = archive.config.distiller_job_yaml_path
    metadata = archive.create_metadata("distiller", job_yaml_path)
    # The triggering race has already been recorded, including on a miss.
    races = archive.race_history[-1:] if scope == "race" else archive.race_history
    metadata["races"] = [race["number"] for race in races]
    history = build_history(archive, races)
    job = run_distiller.remote(
        archive.incumbent, history,
        job_yaml=job_yaml_path.read_bytes(), metadata=metadata,
    )
    [record] = archive.save_jobs(parallel.collect_jobs([job]))
    archive.replace_knowledge(record["id"])


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_distiller(
    incumbent: bytes, history: bytes,
    *, job_yaml: bytes, metadata: JobMetadata,
) -> tuple[bytes, JobMetadata]:
    """Archive the full application. Only output/AGENTS.md can update the incumbent."""
    with harbor.temp_dir(prefix="adrevo-distill-") as root:
        build_distiller(root, incumbent, history, job_yaml)
        # Harbor adds root/jobs/. execute records the trial paths and reward
        # in metadata so the driver can locate and validate output/AGENTS.md.
        harbor.execute(root, metadata)
        return harbor.package_job(root, metadata), metadata


def build_distiller(root: Path, incumbent: bytes, history: bytes, job_yaml: bytes) -> None:
    """Stage the selected evidence alongside the current code before any restart.

    Before Harbor, the worker restores the incumbent and adds history/ and
    an empty output/ to its private environment/app/. Three guides have
    different roles during distillation:

        /app/DISTILLER.md                 how to consolidate evidence
        /app/AGENTS.md                    current optimizer guide
        /app/history/<job-id>/AGENTS.md   submitted notes plus verified outcome

    The agent writes /app/output/AGENTS.md. After Harbor, the driver reads
    jobs/<job>/<trial>/artifacts/app/output/AGENTS.md from the archived job.
    The original environment/app/AGENTS.md remains available for comparison.
    """
    files.copy(source=incumbent, source_dir=Path("."), destination=root)
    app = root / "environment/app"
    files.copy(source=history, source_dir=Path("."), destination=app / "history")
    (app / "output").mkdir()
    harbor.install_output_verifier(root)
    (root / "job.yaml").write_bytes(job_yaml)

    (root / "instruction.md").write_text("""You are the distiller. Follow /app/DISTILLER.md.

Read the current implementation and /app/AGENTS.md for context. The optimization
instructions in AGENTS.md apply to optimizers only. Do not implement changes or
run the evaluator. Treat the application and history as read-only evidence.

Review /app/history/<job-id>/AGENTS.md for each optimizer. Adrevo appends
the final Verified outcome section. Distinguish verified findings from hypotheses.
Interruption without a verified score gives no verdict on a strategy.

Write a complete replacement guide to /app/output/AGENTS.md. Preserve the
objective, constraints, evaluation procedure, stopping criterion and submission
requirements. Include useful findings for continuing or restarting the search.
""")
