"""Revise each strategy against a frozen snapshot of all peers.

Inputs under /app/input are objective.md, app/, optional recent-race/ and
proposals.json keyed by worker ID. The prompt identifies the current worker.
Harbor checks /app/output/strategy.md. The driver rejects blank revisions
before routing them to the next round or the optimizer in the same slot.
"""

import json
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


def build_negotiation(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, guidance: str | None, image: str, timeout_sec: float, worker_id: int, proposals: list[str],
) -> None:
    """Collect a revised strategy in /app/output/strategy.md.

    environment/input/
        objective.md
        app/
        recent-race/         optional
        proposals.json       previous round keyed by zero-based worker ID
    """
    inputs = task / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(read_text(initial, "instruction.md"))
    restore_app(inputs / "app", initial, source, guidance=guidance)
    if evidence is not None:
        extract_tree(evidence, inputs / "recent-race")
    snapshot = dict(enumerate(proposals))
    (inputs / "proposals.json").write_text(json.dumps(snapshot, indent=2) + "\n")

    prompt = f"""You are worker {worker_id}. Read proposals.json for
the previous round of proposals from all workers. Read objective.md, app/
and recent-race/ if present for context.

Revise your own strategy to complement the others. When two proposals overlap,
the lower ID keeps its direction by default. The higher ID should diversify
unless replication is especially valuable. Return only your own proposal."""
    write_dockerfile(task, image)
    write_task_config(task, timeout_sec)
    write_instruction(task, prompt, output=OUTPUT)
    write_file_verifier(task, output=OUTPUT)


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_negotiation(
    initial: bytes, source: bytes | None, evidence: bytes | None,
    *, guidance: str | None, settings: dict, metadata: dict, image: str, timeout_sec: float, stop,
    worker_id: int, proposals: list[str],
) -> tuple[bytes, dict]:
    """Build and run one negotiation, then package it before cleanup."""
    with TemporaryDirectory(prefix="adrevo-negotiate-") as directory:
        root = Path(directory).resolve()
        build_negotiation(
            root / "task", initial, source, evidence,
            guidance=guidance, image=image, timeout_sec=timeout_sec,
            worker_id=worker_id, proposals=proposals,
        )
        write_job(root, settings, timeout_sec=timeout_sec, artifacts=["/app/output"])
        execute(root, stop, metadata)
        return package_experiment(root, metadata), metadata


def read_negotiation(archive: Archive, metadata: dict) -> str:
    """Require a verified, nonblank strategy.md."""
    return read_verified_file(archive.load(metadata["id"]), metadata, OUTPUT)


def negotiate(
    archive: Archive, tier: Tier, evidence: bytes | None,
    round_no: int, proposals: list[str],
) -> list[tuple[str, str]]:
    """Return (strategy, experiment ID) pairs in worker order."""
    if len(proposals) != len(tier.workers()):
        raise ValueError("Negotiation needs one proposal per worker")
    stop = Cancellation.remote()
    submissions = (
        run_negotiation.remote(
            archive.initial, archive.incumbent, evidence, guidance=archive.guidance_for_race,
            settings=load_template(template),
            metadata=archive.metadata("negotiate", template, tier, slot, round_no),
            image=archive.config.auxiliary_image,
            timeout_sec=archive.config.coordination_seconds,
            worker_id=slot, proposals=proposals,
            stop=stop,
        )
        for slot, template in enumerate(tier.workers())
    )
    records = collect(archive, stop, submissions)
    return [(read_negotiation(archive, record), record["id"]) for record in records]
