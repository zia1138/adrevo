"""Generate one independent strategy per optimizer.

The incumbent workspace and its project guide are under /app/input/app/.
Harbor checks /app/output/strategy.md. The driver rejects blank text and
pairs each strategy with its trial ID for negotiation or optimization.
"""

from pathlib import Path

import ray

from adrevo import harbor, parallel
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.records import Strategy, TrialMetadata

OUTPUT = "strategy.md"


# Driver orchestration

def propose(archive: Archive, tier: Tier) -> list[Strategy]:
    """Return strategies in worker order, each linked to its own trial."""
    trials = []
    try:
        for slot, job_yaml_path in enumerate(tier.job_yaml_paths()):
            trial = run_proposal.remote(
                archive.incumbent,
                job_yaml=job_yaml_path.read_bytes(),
                metadata=archive.create_metadata("propose", job_yaml_path, tier, slot),
                timeout_sec=archive.config.coordination_seconds,
            )
            trials.append(trial)
    except (Exception, KeyboardInterrupt):
        # Keep any finished peers if a later submission fails.
        archive.save_trials(parallel.cancel_and_collect(trials))
        raise

    records = archive.save_trials(parallel.collect_trials(trials))

    return [read_proposal(archive, record) for record in records]


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_proposal(
    snapshot: bytes,
    *, job_yaml: bytes, metadata: TrialMetadata, timeout_sec: float,
) -> tuple[bytes, TrialMetadata]:
    """Build and run one proposal, then package it before cleanup."""
    with harbor.temp_dir(prefix="adrevo-propose-") as root:
        build_proposal(root, snapshot, timeout_sec=timeout_sec)
        harbor.write_auxiliary_job(root, job_yaml)
        harbor.execute(root, metadata)
        return harbor.package_trial(root, metadata), metadata


# Harbor task and prompt

def build_proposal(root: Path, snapshot: bytes, *, timeout_sec: float) -> None:
    """Collect one independent hypothesis in /app/output/strategy.md.

    environment/input/
        app/
    """
    harbor.prepare_auxiliary_inputs(root, snapshot)

    (root / "instruction.md").write_text(f"""Propose one strategy for another agent to implement.

Read /app/input/app/AGENTS.md for the objective, constraints and prior findings.
Inspect the current implementation in /app/input/app/. Treat the workspace as
read-only. Leave implementation and evaluation to the optimizer.

Write a concise proposal to /app/output/{OUTPUT}. Explain your hypothesis,
why it could improve the objective and the first experiment to try. If a
similar approach failed before, explain what has changed.
""")
    harbor.write_auxiliary_dockerfile(root)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_file_verifier(root, output=OUTPUT)


# Output interpretation

def read_proposal(archive: Archive, metadata: TrialMetadata) -> Strategy:
    """Require a verified, nonblank strategy.md."""
    text = harbor.read_verified_file(archive.load_trial(metadata["id"]), metadata, OUTPUT)
    return Strategy(text, metadata["id"])
