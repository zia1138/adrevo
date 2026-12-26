"""Consolidate optimizer knowledge without modifying any archived application.

Both scopes use the same Harbor task. Only the selected races change.
The incumbent supplies the current code, even when a restart will follow.
"""

from pathlib import Path
from typing import Literal

import ray
from loguru import logger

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
    logger.info(
        "{} | preparing evidence from {} races for distillation with {}",
        metadata["id"], len(races), job_yaml_path.name,
    )
    history = build_history(archive, races)
    stop_signal = parallel.StopSignal.remote()
    job = run_distiller.remote(
        archive.incumbent, history,
        job_yaml=job_yaml_path.read_bytes(), metadata=metadata, stop_signal=stop_signal,
    )
    [record] = archive.save_jobs(parallel.collect_jobs([job], stop_signal))
    archive.replace_knowledge(record["id"])
    logger.info("{} | installed updated KNOWLEDGE.md", record["id"])


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_distiller(
    incumbent: bytes, history: bytes,
    *, job_yaml: bytes, metadata: JobMetadata, stop_signal,
) -> tuple[bytes, JobMetadata]:
    """Archive the full application. Only output/KNOWLEDGE.md can update the incumbent."""
    with harbor.temp_dir(prefix="adrevo-distill-") as root:
        build_distiller(root, incumbent, history, job_yaml)
        # Harbor adds root/jobs/. execute records the trial paths and reward
        # in metadata so the driver can locate and validate output/KNOWLEDGE.md.
        harbor.execute(root, metadata, stop_signal)
        return harbor.package_job(root, metadata), metadata


def build_distiller(root: Path, incumbent: bytes, history: bytes, job_yaml: bytes) -> None:
    """Stage the selected evidence alongside the current code before any restart.

    Before Harbor, the worker restores the incumbent and adds history/ and
    an empty output/ to its private environment/app/. The distiller reads:

        /app/OBJECTIVE.md                   fixed optimization requirements
        /app/DISTILLER.md                   how to consolidate evidence
        /app/KNOWLEDGE.md                   current findings, if present
        /app/history/<job-id>/KNOWLEDGE.md  submitted notes plus verified outcome

    The driver reads the replacement from the archived job at
    jobs/<job>/<trial>/artifacts/app/output/KNOWLEDGE.md.
    """
    files.copy(source=incumbent, source_dir=Path("."), destination=root)
    app = root / "environment/app"
    files.copy(source=history, source_dir=Path("."), destination=app / "history")
    (app / "output").mkdir()
    harbor.install_output_verifier(root)
    (root / "job.yaml").write_bytes(job_yaml)

    (root / "instruction.md").write_text("""You are the distiller. Follow /app/DISTILLER.md.

Read /app/OBJECTIVE.md for the fixed requirements. Inspect the implementation
and read /app/KNOWLEDGE.md if present. Do not implement changes or run the
evaluator. Treat the application and history as read-only evidence.

Review /app/history/<job-id>/KNOWLEDGE.md for each optimizer. Adrevo appends
the final Verified outcome section. Distinguish verified findings from hypotheses.
Interruption without a verified score gives no verdict on a strategy.

Write a complete, nonempty /app/output/KNOWLEDGE.md. Retain useful prior
findings and include evidence for continuing or restarting the search.
Keep the objective and evaluation instructions in OBJECTIVE.md unchanged.
""")
