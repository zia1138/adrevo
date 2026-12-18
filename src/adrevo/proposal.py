"""Generate one independent strategy per optimizer.

Inputs under /app/input are objective.md, app/ and optional recent-race/.
Harbor checks /app/output/strategy.md. The driver rejects blank text and
pairs each strategy with its experiment ID for negotiation or optimization.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.experiment import extract_tree, package_experiment, read_text, restore_app
from adrevo.harbor import (
    Cancellation, collect, execute, read_verified_file, write_dockerfile,
    write_file_verifier, write_instruction, write_job, write_task_config,
)
from adrevo.project import load_template

OUTPUT = "strategy.md"


def build_proposal(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, guidance: str | None, image: str, timeout_sec: float,
) -> None:
    """Collect one independent hypothesis in /app/output/strategy.md.

    environment/input/
        objective.md
        app/
        recent-race/         optional evidence from the preceding race
    """
    inputs = task / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(read_text(initial, "instruction.md"))
    restore_app(inputs / "app", initial, source, guidance=guidance)
    if evidence is not None:
        extract_tree(evidence, inputs / "recent-race")

    prompt = """Read objective.md, the app/ workspace, any AGENTS.md and recent-race/
if present. Independently propose a promising engineering strategy. Briefly
explain the hypothesis, likely benefit and first experiment."""
    write_dockerfile(task, image)
    write_task_config(task, timeout_sec)
    write_instruction(task, prompt, output=OUTPUT)
    write_file_verifier(task, output=OUTPUT)


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_proposal(
    initial: bytes, source: bytes | None, evidence: bytes | None,
    *, guidance: str | None, settings: dict, metadata: dict, image: str, timeout_sec: float, stop,
) -> tuple[bytes, dict]:
    """Build and run one proposal, then package it before cleanup."""
    with TemporaryDirectory(prefix="adrevo-propose-") as directory:
        root = Path(directory).resolve()
        build_proposal(
            root / "task", initial, source, evidence,
            guidance=guidance, image=image, timeout_sec=timeout_sec,
        )
        write_job(root, settings, timeout_sec=timeout_sec, artifacts=["/app/output"])
        execute(root, stop, metadata)
        return package_experiment(root, metadata), metadata


def read_proposal(archive: Archive, metadata: dict) -> str:
    """Require a verified, nonblank strategy.md."""
    return read_verified_file(archive.load(metadata["id"]), metadata, OUTPUT)


def propose(
    archive: Archive, tier: Tier, evidence: bytes | None,
) -> list[tuple[str, str]]:
    """Return (strategy, experiment ID) pairs in worker order."""
    stop = Cancellation.remote()
    submissions = (
        run_proposal.remote(
            archive.initial, archive.incumbent, evidence, guidance=archive.guidance_for_race,
            settings=load_template(template),
            metadata=archive.metadata("propose", template, tier, slot),
            image=archive.config.auxiliary_image,
            timeout_sec=archive.config.coordination_seconds,
            stop=stop,
        )
        for slot, template in enumerate(tier.workers())
    )
    records = collect(archive, stop, submissions)
    return [(read_proposal(archive, record), record["id"]) for record in records]
