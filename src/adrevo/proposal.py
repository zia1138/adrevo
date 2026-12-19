"""Generate one independent strategy per optimizer.

Inputs under /app/input are objective.md, app/ and optional recent-race/.
Harbor checks /app/output/strategy.md. The driver rejects blank text and
pairs each strategy with its trial ID for negotiation or optimization.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo import harbor
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.tarball import extract_tree, package_trial, read_text

OUTPUT = "strategy.md"


def build_proposal(
    root: Path, snapshot: bytes, evidence: bytes | None,
    *, image: str, timeout_sec: float,
) -> None:
    """Collect one independent hypothesis in /app/output/strategy.md.

    environment/input/
        objective.md
        app/
        recent-race/         optional evidence from the preceding race
    """
    inputs = root / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(read_text(snapshot, "instruction.md"))
    extract_tree(snapshot, inputs / "app", Path("environment/app"))
    if evidence is not None:
        extract_tree(evidence, inputs / "recent-race")

    prompt = """Read objective.md, the app/ workspace, any AGENTS.md and recent-race/
if present. Independently propose a promising engineering strategy. Briefly
explain the hypothesis, likely benefit and first experiment."""
    harbor.write_dockerfile(root, image)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_instruction(root, prompt, output=OUTPUT)
    harbor.write_file_verifier(root, output=OUTPUT)


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_proposal(
    snapshot: bytes, evidence: bytes | None,
    *, settings: dict, metadata: dict, image: str, timeout_sec: float,
) -> tuple[bytes, dict]:
    """Build and run one proposal, then package it before cleanup."""
    with TemporaryDirectory(prefix="adrevo-propose-") as directory:
        root = Path(directory).resolve()
        build_proposal(
            root, snapshot, evidence,
            image=image, timeout_sec=timeout_sec,
        )
        harbor.write_job(root, settings, timeout_sec=timeout_sec, artifacts=["/app/output"])
        harbor.execute(root, metadata)
        return package_trial(root, metadata), metadata


def read_proposal(archive: Archive, metadata: dict) -> str:
    """Require a verified, nonblank strategy.md."""
    return harbor.read_verified_file(archive.load(metadata["id"]), metadata, OUTPUT)


def propose(
    archive: Archive, tier: Tier, evidence: bytes | None,
) -> list[tuple[str, str]]:
    """Return (strategy, trial ID) pairs in worker order."""
    trials = []
    try:
        for slot, template in enumerate(tier.workers()):
            trial = run_proposal.remote(
                archive.incumbent, evidence,
                settings=harbor.load_template(template),
                metadata=archive.create_metadata("propose", template, tier, slot),
                image=archive.config.auxiliary_image,
                timeout_sec=archive.config.coordination_seconds,
            )
            trials.append(trial)
    except (Exception, KeyboardInterrupt):
        # Keep any finished peers if a later submission fails.
        archive.save_trials(harbor.cancel_and_collect(trials))
        raise

    records = archive.save_trials(harbor.collect_trials(trials))

    return [(read_proposal(archive, record), record["id"]) for record in records]
