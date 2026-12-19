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

from adrevo import harbor
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.tarball import extract_tree, package_trial, read_text

OUTPUT = "strategy.md"


def build_negotiation(
    root: Path, snapshot: bytes, evidence: bytes | None,
    *, image: str, timeout_sec: float, worker_id: int, proposals: list[str],
) -> None:
    """Collect a revised strategy in /app/output/strategy.md.

    environment/input/
        objective.md
        app/
        recent-race/         optional
        proposals.json       previous round keyed by zero-based worker ID
    """
    inputs = root / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(read_text(snapshot, "instruction.md"))
    extract_tree(snapshot, inputs / "app", Path("environment/app"))
    if evidence is not None:
        extract_tree(evidence, inputs / "recent-race")
    by_worker = dict(enumerate(proposals))
    (inputs / "proposals.json").write_text(json.dumps(by_worker, indent=2) + "\n")

    prompt = f"""You are worker {worker_id}. Read proposals.json for
the previous round of proposals from all workers. Read objective.md, app/
and recent-race/ if present for context.

Revise your own strategy to complement the others. When two proposals overlap,
the lower ID keeps its direction by default. The higher ID should diversify
unless replication is especially valuable. Return only your own proposal."""
    harbor.write_dockerfile(root, image)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_instruction(root, prompt, output=OUTPUT)
    harbor.write_file_verifier(root, output=OUTPUT)


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_negotiation(
    snapshot: bytes, evidence: bytes | None,
    *, settings: dict, metadata: dict, image: str, timeout_sec: float,
    worker_id: int, proposals: list[str],
) -> tuple[bytes, dict]:
    """Build and run one negotiation, then package it before cleanup."""
    with TemporaryDirectory(prefix="adrevo-negotiate-") as directory:
        root = Path(directory).resolve()
        build_negotiation(
            root, snapshot, evidence,
            image=image, timeout_sec=timeout_sec,
            worker_id=worker_id, proposals=proposals,
        )
        harbor.write_job(root, settings, timeout_sec=timeout_sec, artifacts=["/app/output"])
        harbor.execute(root, metadata)
        return package_trial(root, metadata), metadata


def read_negotiation(archive: Archive, metadata: dict) -> str:
    """Require a verified, nonblank strategy.md."""
    return harbor.read_verified_file(archive.load(metadata["id"]), metadata, OUTPUT)


def negotiate(
    archive: Archive, tier: Tier, evidence: bytes | None,
    round_no: int, proposals: list[str],
) -> list[tuple[str, str]]:
    """Return (strategy, trial ID) pairs in worker order."""
    if len(proposals) != len(tier.workers()):
        raise ValueError("Negotiation needs one proposal per worker")
    trials = []
    try:
        for slot, template in enumerate(tier.workers()):
            trial = run_negotiation.remote(
                archive.incumbent, evidence,
                settings=harbor.load_template(template),
                metadata=archive.create_metadata("negotiate", template, tier, slot, round_no),
                image=archive.config.auxiliary_image,
                timeout_sec=archive.config.coordination_seconds,
                worker_id=slot, proposals=proposals,
            )
            trials.append(trial)
    except (Exception, KeyboardInterrupt):
        # Keep any finished peers if a later submission fails.
        archive.save_trials(harbor.cancel_and_collect(trials))
        raise

    records = archive.save_trials(harbor.collect_trials(trials))

    return [(read_negotiation(archive, record), record["id"]) for record in records]
