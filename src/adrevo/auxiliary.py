"""Generate ordinary Harbor tasks whose deliverable is a single text file.

Planning runs before a race to choose what to try. Distillation runs after
a tier stalls to decide what future agents should know. Both need the
objective, starting code and evidence. A small verifier checks that an
answer was produced. Only optimization trials can change the best score.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo.archive import Archive
from adrevo.experiment import package_experiment, read_text
from adrevo.harbor import Cancellation, execute, finish, save_return, write_auxiliary_job
from adrevo.project import load_template
from adrevo.tasks import AUXILIARY_OUTPUTS, auxiliary_timeout, build_auxiliary_task


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_auxiliary(
    initial: bytes, source: bytes | None, evidence: bytes | None,
    *,
    settings: dict,
    metadata: dict,
    image: str,
    timeout_sec: float,
    stop,
    proposals: list[str] | None = None,
    workers: list[dict] | None = None,
) -> tuple[bytes, dict]:
    """Keep the original benchmark outside the task that gets packaged."""
    with TemporaryDirectory(prefix="adrevo-aux-") as directory:
        root = Path(directory).resolve()
        build_auxiliary_task(
            root / "task", initial, source, evidence,
            kind=metadata["kind"], worker_id=metadata["worker"],
            image=image, timeout_sec=timeout_sec, proposals=proposals, workers=workers,
        )
        write_auxiliary_job(root, settings, timeout_sec=timeout_sec)
        execute(root, stop, metadata)
        return package_experiment(root, metadata), metadata


def read_response(archive: Archive, metadata: dict) -> str:
    """Validate one archived file. The coordinator checks any JSON schema."""
    output = AUXILIARY_OUTPUTS[metadata["kind"]]
    rewards = metadata.get("rewards") or {}
    if rewards.get("reward") != 1:
        raise RuntimeError(f"{metadata['id']} failed to produce {output}")
    path = f"{metadata['directory']}/artifacts/app/output/{output}"
    text = read_text(archive.load(metadata["id"]), path)
    if not text.strip():
        raise ValueError(f"Empty {output} in {metadata['id']}")
    return text


def run_all(
    archive: Archive,
    jobs: list[tuple[Path, dict]],
    evidence: bytes | None,
    *,
    proposals: list[str] | None = None,
    workers: list[dict] | None = None,
) -> list[str]:
    """Run one batch of (job template, trial metadata) pairs in worker order.

    Every peer sees the same proposal snapshot. The portfolio generator
    instead receives descriptions of the optimizer slots.
    """
    stop = Cancellation.remote()
    # Map the metadata reference to the corresponding tarball reference.
    pending = {}
    completed = []
    try:
        for template, metadata in jobs:
            data_ref, meta_ref = run_auxiliary.remote(
                archive.initial,
                archive.incumbent or archive.guidance,
                evidence,
                settings=load_template(template),
                metadata=metadata,
                image=archive.config.auxiliary_image,
                timeout_sec=auxiliary_timeout(archive.config, metadata["kind"]),
                stop=stop,
                proposals=proposals,
                workers=workers,
            )
            pending[meta_ref] = data_ref
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            ref = ready[0]
            metadata = ray.get(ref)
            save_return(pending, ref, metadata, archive)
            completed.append(metadata)
    finally:
        finish(pending, completed, stop, archive)
    return [read_response(archive, record) for record in completed]
