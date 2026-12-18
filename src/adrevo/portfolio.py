"""Assign strategies to all optimizer slots in one Harbor trial.

Inputs under /app/input are objective.md, app/, optional recent-race/ and
workers.json in assignment order. Harbor checks /app/output/strategies.json.
The driver requires a JSON array of one nonblank string per slot. All
strategies share the generator's experiment ID.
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

OUTPUT = "strategies.json"


def build_portfolio(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, guidance: str | None, image: str, timeout_sec: float, workers: list[dict],
) -> None:
    """Collect a JSON array in /app/output/strategies.json.

    environment/input/
        objective.md
        app/
        recent-race/         optional
        workers.json         ordered public descriptions of the optimizer slots
    """
    inputs = task / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(read_text(initial, "instruction.md"))
    restore_app(inputs / "app", initial, source, guidance=guidance)
    if evidence is not None:
        extract_tree(evidence, inputs / "recent-race")
    (inputs / "workers.json").write_text(json.dumps(workers, indent=2) + "\n")
    count = len(workers)

    prompt = f"""Read objective.md, app/, any AGENTS.md and recent-race/ if present.
Read workers.json for worker capabilities and output order. Propose {count}
complementary engineering strategies to maximize the team's best verified
improvement. Favor diversity unless replication looks more promising. Give
each worker a starting hypothesis and room to experiment.

Return a JSON array of exactly {count} nonempty strings in worker order.
Omit Markdown fences and any additional prose."""
    write_dockerfile(task, image)
    write_task_config(task, timeout_sec)
    write_instruction(task, prompt, output=OUTPUT)
    write_file_verifier(task, output=OUTPUT)


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_portfolio(
    initial: bytes, source: bytes | None, evidence: bytes | None,
    *, guidance: str | None, settings: dict, metadata: dict, image: str, timeout_sec: float, stop,
    workers: list[dict],
) -> tuple[bytes, dict]:
    """Build and run one portfolio, then package it before cleanup."""
    with TemporaryDirectory(prefix="adrevo-portfolio-") as directory:
        root = Path(directory).resolve()
        build_portfolio(
            root / "task", initial, source, evidence,
            guidance=guidance, image=image, timeout_sec=timeout_sec,
            workers=workers,
        )
        write_job(root, settings, timeout_sec=timeout_sec, artifacts=["/app/output"])
        execute(root, stop, metadata)
        return package_experiment(root, metadata), metadata


def read_portfolio(archive: Archive, metadata: dict, count: int) -> list[str]:
    """Reject malformed portfolios before assigning any strategies."""
    text = read_verified_file(archive.load(metadata["id"]), metadata, OUTPUT)
    strategies = json.loads(text)
    if (
        not isinstance(strategies, list)
        or len(strategies) != count
        or any(not isinstance(s, str) or not s.strip() for s in strategies)
    ):
        raise ValueError(f"Expected {count} strategy strings in {metadata['id']}")
    return strategies


def worker_specs(tier: Tier) -> list[dict]:
    """Describe each slot for the portfolio prompt without exposing credentials.

    worker_id is the zero-based output position. job_config is the YAML
    filename, harness is the agent name or import path, and model is the
    configured model name if supplied. Slots can share all three settings.
    """
    slots = []
    for i, path in enumerate(tier.workers()):
        agent = load_template(path)["agents"][0]
        slots.append({
            "worker_id": i, "job_config": path.name,
            "harness": agent.get("name") or agent.get("import_path"),
            "model": agent.get("model_name"),
        })
    return slots


def portfolio(archive: Archive, tier: Tier, evidence: bytes | None) -> list[tuple[str, str]]:
    """Keep the shared generator ID for every strategy in this race."""
    slots = worker_specs(tier)
    template = archive.config.strategy_generator_yaml
    if template is None or not slots:
        raise ValueError("Portfolio generation requires a generator and worker slots")
    stop = Cancellation.remote()
    submission = run_portfolio.remote(
        archive.initial, archive.incumbent, evidence, guidance=archive.guidance_for_race,
        settings=load_template(template),
        metadata=archive.metadata("portfolio", template, tier),
        image=archive.config.auxiliary_image,
        timeout_sec=archive.config.coordination_seconds,
        workers=slots, stop=stop,
    )
    [record] = collect(archive, stop, [submission])
    strategies = read_portfolio(archive, record, len(slots))
    return [(strategy, record["id"]) for strategy in strategies]
