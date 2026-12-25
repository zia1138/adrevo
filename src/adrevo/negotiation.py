"""Revise each strategy against a frozen snapshot of all peers.

Inputs under /app/input are the incumbent app/ workspace and
proposals.json keyed by worker ID. The prompt identifies the current worker.
Harbor checks /app/output/strategy.md. The driver rejects blank revisions
before routing them to the next round or the optimizer in the same slot.
"""

import json
from pathlib import Path

import ray

from adrevo import harbor, parallel
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.records import Strategy, TrialMetadata

OUTPUT = "strategy.md"


# Driver orchestration

def negotiate(
    archive: Archive, tier: Tier,
    round_no: int, proposals: list[str],
) -> list[Strategy]:
    """Return strategies in worker order, each linked to its own trial."""
    job_yaml_paths = tier.job_yaml_paths()
    if len(proposals) != len(job_yaml_paths):
        raise ValueError("Negotiation needs one proposal per worker")
    trials = []
    try:
        for slot, job_yaml_path in enumerate(job_yaml_paths):
            trial = run_negotiation.remote(
                archive.incumbent,
                job_yaml=job_yaml_path.read_bytes(),
                metadata=archive.create_metadata("negotiate", job_yaml_path, tier, slot, round_no),
                timeout_sec=archive.config.coordination_seconds,
                worker_id=slot, proposals=proposals,
            )
            trials.append(trial)
    except (Exception, KeyboardInterrupt):
        # Keep any finished peers if a later submission fails.
        archive.save_trials(parallel.cancel_and_collect(trials))
        raise

    records = archive.save_trials(parallel.collect_trials(trials))

    return [read_negotiation(archive, record) for record in records]


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_negotiation(
    snapshot: bytes,
    *, job_yaml: bytes, metadata: TrialMetadata, timeout_sec: float,
    worker_id: int, proposals: list[str],
) -> tuple[bytes, TrialMetadata]:
    """Build and run one negotiation, then package it before cleanup."""
    with harbor.temp_dir(prefix="adrevo-negotiate-") as root:
        build_negotiation(
            root, snapshot,
            timeout_sec=timeout_sec,
            worker_id=worker_id, proposals=proposals,
        )
        harbor.write_auxiliary_job(root, job_yaml)
        harbor.execute(root, metadata)
        return harbor.package_trial(root, metadata), metadata


# Harbor task and prompt

def build_negotiation(
    root: Path, snapshot: bytes,
    *, timeout_sec: float, worker_id: int, proposals: list[str],
) -> None:
    """Collect a revised strategy in /app/output/strategy.md.

    environment/input/
        app/
        proposals.json       previous round keyed by zero-based worker ID
    """
    inputs = harbor.prepare_auxiliary_inputs(root, snapshot)
    by_worker = dict(enumerate(proposals))
    (inputs / "proposals.json").write_text(json.dumps(by_worker, indent=2) + "\n")

    (root / "instruction.md").write_text(f"""You are worker {worker_id}. Revise your own proposed strategy.

Read /app/input/app/AGENTS.md for the objective, constraints and prior findings.
Inspect the current implementation in /app/input/app/ and all proposals in
/app/input/proposals.json, keyed by worker ID. Treat these inputs as read-only.
Leave implementation and evaluation to the optimizer.

Choose a direction that complements your peers. When proposals overlap, the
lower ID keeps its direction by default. The higher ID should diversify unless
replication is especially valuable. Justify revisiting any known failure.

Write only your revised strategy to /app/output/{OUTPUT}. Include the hypothesis,
expected benefit and first experiment so the optimizer can use it on its own.
""")
    harbor.write_auxiliary_dockerfile(root)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_file_verifier(root, output=OUTPUT)


# Output interpretation

def read_negotiation(archive: Archive, metadata: TrialMetadata) -> Strategy:
    """Require a verified, nonblank strategy.md."""
    text = harbor.read_verified_file(archive.load_trial(metadata["id"]), metadata, OUTPUT)
    return Strategy(text, metadata["id"])
