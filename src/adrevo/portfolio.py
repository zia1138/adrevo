"""Assign strategies to all optimizer slots in one Harbor trial.

Inputs under /app/input are objective.md, app/, optional recent-race/ and
workers.json in assignment order. Harbor checks /app/output/strategies.json.
The driver requires a JSON array of one nonblank string per slot. All
strategies share the generator's trial ID.
"""

import json
from pathlib import Path

import ray

from adrevo import harbor, tarball
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.records import TrialMetadata

OUTPUT = "strategies.json"


def portfolio(archive: Archive, tier: Tier, evidence: bytes | None) -> list[tuple[str, str]]:
    """Keep the shared generator ID for every strategy in this race."""
    slots = worker_specs(tier)
    template = archive.config.strategy_generator_yaml
    if template is None or not slots:
        raise ValueError("Portfolio generation requires a generator and worker slots")
    trial = run_portfolio.remote(
        archive.incumbent, evidence,
        settings=harbor.load_template(template),
        metadata=archive.create_metadata("portfolio", template, tier),
        image=archive.config.auxiliary_image,
        timeout_sec=archive.config.coordination_seconds,
        workers=slots,
    )
    [record] = archive.save_trials(harbor.collect_trials([trial]))

    strategies = read_portfolio(archive, record, len(slots))
    return [(strategy, record["id"]) for strategy in strategies]


def worker_specs(tier: Tier) -> list[dict]:
    """Describe each slot for the portfolio prompt without exposing credentials.

    worker_id is the zero-based output position. job_config is the YAML
    filename, harness is the agent name or import path, and model is the
    configured model name if supplied. Slots can share all three settings.
    """
    slots = []
    for i, path in enumerate(tier.workers()):
        agent = harbor.load_template(path)["agents"][0]
        slots.append({
            "worker_id": i, "job_config": path.name,
            "harness": agent.get("name") or agent.get("import_path"),
            "model": agent.get("model_name"),
        })
    return slots


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_portfolio(
    snapshot: bytes, evidence: bytes | None,
    *, settings: dict, metadata: TrialMetadata, image: str, timeout_sec: float,
    workers: list[dict],
) -> tuple[bytes, TrialMetadata]:
    """Build and run one portfolio, then package it before cleanup."""
    with harbor.temp_dir(prefix="adrevo-portfolio-") as root:
        build_portfolio(
            root, snapshot, evidence,
            image=image, timeout_sec=timeout_sec,
            workers=workers,
        )
        harbor.write_job(root, settings, timeout_sec=timeout_sec, artifacts=["/app/output"])
        harbor.execute(root, metadata)
        return tarball.package_trial(root, metadata), metadata


def build_portfolio(
    root: Path, snapshot: bytes, evidence: bytes | None,
    *, image: str, timeout_sec: float, workers: list[dict],
) -> None:
    """Collect a JSON array in /app/output/strategies.json.

    environment/input/
        objective.md
        app/
        recent-race/         optional
        workers.json         ordered public descriptions of the optimizer slots
    """
    inputs = root / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(tarball.read_text(snapshot, "instruction.md"))
    tarball.extract_tree(snapshot, inputs / "app", Path("environment/app"))
    if evidence is not None:
        tarball.extract_tree(evidence, inputs / "recent-race")
    (inputs / "workers.json").write_text(json.dumps(workers, indent=2) + "\n")
    count = len(workers)

    prompt = f"""Read objective.md, app/, any AGENTS.md and recent-race/ if present.
Read workers.json for worker capabilities and output order. Propose {count}
complementary engineering strategies to maximize the team's best verified
improvement. Favor diversity unless replication looks more promising. Give
each worker a starting hypothesis and room to experiment.

Return a JSON array of exactly {count} nonempty strings in worker order.
Omit Markdown fences and any additional prose."""
    harbor.write_dockerfile(root, image)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_instruction(root, prompt, output=OUTPUT)
    harbor.write_file_verifier(root, output=OUTPUT)


def read_portfolio(archive: Archive, metadata: TrialMetadata, count: int) -> list[str]:
    """Reject malformed portfolios before assigning any strategies."""
    text = harbor.read_verified_file(archive.load_trial(metadata["id"]), metadata, OUTPUT)
    strategies = json.loads(text)
    if (
        not isinstance(strategies, list)
        or len(strategies) != count
        or any(not isinstance(s, str) or not s.strip() for s in strategies)
    ):
        raise ValueError(f"Expected {count} strategy strings in {metadata['id']}")
    return strategies
