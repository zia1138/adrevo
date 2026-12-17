"""Generate ordinary Harbor tasks whose deliverable is a single text file."""

import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo.archive import Archive
from adrevo.evidence import extract_evidence
from adrevo.experiment import package_experiment, read_text, restore_task
from adrevo.harbor import Cancellation, execute, finish, save_return, write_job
from adrevo.project import load_template


@dataclass(frozen=True)
class AuxiliaryRequest:
    """Inputs for one generated task. output is relative to /app/output."""

    metadata: dict
    settings: dict
    image: str
    prompt: str
    output: str
    timeout_sec: float


def auxiliary_request(
    archive: Archive, template: Path, metadata: dict, prompt: str, output: str,
) -> AuxiliaryRequest:
    """Resolve the job on the driver before dispatching the worker."""
    config = archive.config
    timeout = (config.distillation_seconds if metadata["kind"] == "distill"
               else config.coordination_seconds)
    return AuxiliaryRequest(
        metadata, load_template(template), config.auxiliary_image, prompt, output, timeout,
    )


def prepare_auxiliary(root: Path, request: AuxiliaryRequest, evidence: bytes | None) -> None:
    """Copy selected inputs into a generic task without the benchmark verifier."""
    output = request.output
    task = root / "task"
    env = task / "environment"
    inputs = env / "input"
    inputs.mkdir(parents=True)
    base = root / "base"
    shutil.move(base / "instruction.md", inputs / "objective.md")
    shutil.move(base / "environment" / "app", inputs / "app")
    if evidence:
        name = "history" if request.metadata["kind"] == "distill" else "recent-race"
        extract_evidence(evidence, inputs / name)

    (env / "Dockerfile").write_text(f"""FROM {request.image}
WORKDIR /app
COPY input/ /app/input/
RUN mkdir -p /app/output
""")
    (task / "instruction.md").write_text(request.prompt.strip() + f"""

Read the snapshots in /app/input as data and leave them unchanged. Do not
implement the optimization or run the evaluator. Write your answer to
/app/output/{output}. The verifier checks that this file exists and is nonempty.
""")
    (task / "task.toml").write_text(f"""schema_version = "1.4"
[agent]
timeout_sec = {float(request.timeout_sec)}
[verifier]
timeout_sec = 30.0
""")
    test = task / "tests" / "test.sh"
    test.parent.mkdir()
    test.write_text(f"""#!/bin/sh
mkdir -p /logs/verifier
if [ -f /app/output/{output} ] && [ -s /app/output/{output} ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
""")
    test.chmod(0o755)

    job = request.settings
    # A long optimization override would otherwise outrank task.toml.
    job["agents"][0]["override_timeout_sec"] = float(request.timeout_sec)
    job["agents"][0].pop("max_timeout_sec", None)
    job["agent_timeout_multiplier"] = 1.0
    job["verifier"] = {}
    job["verifier_timeout_multiplier"] = 1.0
    job["artifacts"] = ["/app/output"]


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_auxiliary(
    initial: bytes, source: bytes | None, evidence: bytes | None,
    request: AuxiliaryRequest, stop,
) -> tuple[bytes, dict]:
    """Keep the original benchmark outside the task that gets packaged."""
    with TemporaryDirectory(prefix="adrevo-aux-") as directory:
        root = Path(directory).resolve()
        restore_task(root / "base", initial, source)
        prepare_auxiliary(root, request, evidence)
        write_job(root, request.settings)
        metadata = request.metadata
        execute(root, stop, metadata)
        return package_experiment(root, metadata), metadata


def read_response(archive: Archive, metadata: dict, output: str) -> str:
    """Validate one archived file. The coordinator checks any JSON schema."""
    rewards = metadata.get("rewards") or {}
    if rewards.get("reward") != 1:
        raise RuntimeError(f"{metadata['id']} failed to produce {output}")
    path = f"{metadata['directory']}/artifacts/app/output/{output}"
    text = read_text(archive.load(metadata["id"]), path)
    if not text.strip():
        raise ValueError(f"Empty {output} in {metadata['id']}")
    return text


def run_all(
    archive: Archive, requests: list[AuxiliaryRequest], evidence: bytes | None,
) -> list[str]:
    """Return text in slot order. The driver's request IDs identify the source trials."""
    stop = Cancellation.remote()
    pending = {}
    completed = []
    try:
        for request in requests:
            data_ref, meta_ref = run_auxiliary.remote(
                archive.initial, archive.incumbent or archive.guidance, evidence, request, stop,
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
    return [
        read_response(archive, record, request.output)
        for record, request in zip(completed, requests, strict=True)
    ]
