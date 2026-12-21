"""Generate one independent strategy per optimizer.

Inputs under /app/input are objective.md, app/ and optional recent-race/.
Harbor checks /app/output/strategy.md. The driver rejects blank text and
pairs each strategy with its trial ID for negotiation or optimization.
"""

from pathlib import Path

import ray

from adrevo import harbor, tarball
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.records import TrialMetadata

OUTPUT = "strategy.md"


def propose(
    archive: Archive, tier: Tier, evidence: bytes | None,
) -> list[tuple[str, str]]:
    """Return (strategy, trial ID) pairs in worker order."""
    trials = []
    try:
        for slot, template in enumerate(tier.workers()):
            trial = run_proposal.remote(
                archive.incumbent, evidence,
                agent=harbor.load_agent(template),
                metadata=archive.create_metadata("propose", template, tier, slot),
                timeout_sec=archive.config.coordination_seconds,
            )
            trials.append(trial)
    except (Exception, KeyboardInterrupt):
        # Keep any finished peers if a later submission fails.
        archive.save_trials(harbor.cancel_and_collect(trials))
        raise

    records = archive.save_trials(harbor.collect_trials(trials))

    return [(read_proposal(archive, record), record["id"]) for record in records]


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_proposal(
    snapshot: bytes, evidence: bytes | None,
    *, agent: dict, metadata: TrialMetadata, timeout_sec: float,
) -> tuple[bytes, TrialMetadata]:
    """Build and run one proposal, then package it before cleanup."""
    with harbor.temp_dir(prefix="adrevo-propose-") as root:
        build_proposal(
            root, snapshot, evidence,
            timeout_sec=timeout_sec,
        )
        harbor.write_auxiliary_job(root, agent)
        harbor.execute(root, metadata)
        return tarball.package_trial(root, metadata), metadata


def build_proposal(
    root: Path, snapshot: bytes, evidence: bytes | None,
    *, timeout_sec: float,
) -> None:
    """Collect one independent hypothesis in /app/output/strategy.md.

    environment/input/
        objective.md
        app/
        recent-race/         optional evidence from the preceding race
    """
    inputs = harbor.prepare_auxiliary_inputs(root, snapshot)
    if evidence is not None:
        tarball.extract_tree(evidence, inputs / "recent-race")

    prompt = """Read objective.md, the app/ workspace, any AGENTS.md and recent-race/
if present. Independently propose a promising engineering strategy. Briefly
explain the hypothesis, likely benefit and first experiment."""
    harbor.write_auxiliary_dockerfile(root)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_instruction(root, prompt, output=OUTPUT)
    harbor.write_file_verifier(root, output=OUTPUT)


def read_proposal(archive: Archive, metadata: TrialMetadata) -> str:
    """Require a verified, nonblank strategy.md."""
    return harbor.read_verified_file(archive.load_trial(metadata["id"]), metadata, OUTPUT)
