"""Assign strategies to all optimizer slots in one Harbor trial.

Inputs under /app/input are the incumbent app/ workspace and
workers.json in assignment order. Harbor checks /app/output/strategies.json.
The driver requires a JSON array of one nonblank string per slot. All
strategies share the generator's trial ID.
"""

import json
from pathlib import Path

import ray

from adrevo import harbor, parallel
from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.records import Strategy, TrialMetadata

OUTPUT = "strategies.json"


# Driver orchestration

def portfolio(archive: Archive, tier: Tier) -> list[Strategy]:
    """Keep the shared generator ID for every strategy in this race."""
    slots = worker_specs(tier)
    job_yaml_path = archive.config.strategy_generator_job_yaml_path
    if job_yaml_path is None or not slots:
        raise ValueError("Portfolio generation requires a generator and worker slots")
    trial = run_portfolio.remote(
        archive.incumbent,
        job_yaml=job_yaml_path.read_bytes(),
        metadata=archive.create_metadata("portfolio", job_yaml_path, tier),
        timeout_sec=archive.config.coordination_seconds,
        workers=slots,
    )
    [record] = archive.save_trials(parallel.collect_trials([trial]))

    return read_portfolio(archive, record, len(slots))


def worker_specs(tier: Tier) -> list[dict]:
    """Describe each slot for the portfolio prompt without exposing credentials.

    worker_id is the output position. Only the job filename, harness and
    model are shared with the planner, even when several slots use one job.
    """
    return [
        {
            "worker_id": slot,
            "job_yaml_name": job_yaml_path.name,
            **harbor.describe_agent(job_yaml_path.read_bytes()),
        }
        for slot, job_yaml_path in enumerate(tier.job_yaml_paths())
    ]


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_portfolio(
    snapshot: bytes,
    *, job_yaml: bytes, metadata: TrialMetadata, timeout_sec: float,
    workers: list[dict],
) -> tuple[bytes, TrialMetadata]:
    """Build and run one portfolio, then package it before cleanup."""
    with harbor.temp_dir(prefix="adrevo-portfolio-") as root:
        build_portfolio(
            root, snapshot,
            timeout_sec=timeout_sec,
            workers=workers,
        )
        harbor.write_auxiliary_job(root, job_yaml)
        harbor.execute(root, metadata)
        return harbor.package_trial(root, metadata), metadata


# Harbor task and prompt

def build_portfolio(
    root: Path, snapshot: bytes,
    *, timeout_sec: float, workers: list[dict],
) -> None:
    """Collect a JSON array in /app/output/strategies.json.

    environment/input/
        app/
        workers.json         ordered public descriptions of the optimizer slots
    """
    inputs = harbor.prepare_auxiliary_inputs(root, snapshot)
    (inputs / "workers.json").write_text(json.dumps(workers, indent=2) + "\n")
    count = len(workers)

    (root / "instruction.md").write_text(f"""Plan a portfolio of {count} strategies for parallel optimizers.

Read /app/input/app/AGENTS.md for the objective, constraints and prior findings.
Inspect the implementation in /app/input/app/ and the worker capabilities and
slot order in /app/input/workers.json. Treat these inputs as read-only.
Leave implementation and evaluation to the optimizers.

Choose complementary approaches to maximize the team's best verified result.
Justify revisiting failed approaches or replicating an experiment. Give each
worker a self-contained hypothesis, expected benefit and first experiment.

Write /app/output/{OUTPUT} as a JSON array of exactly {count} nonempty strings,
one per worker in slot order. Omit Markdown fences and additional prose.
""")
    harbor.write_auxiliary_dockerfile(root)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_file_verifier(root, output=OUTPUT)


# Output interpretation

def read_portfolio(archive: Archive, metadata: TrialMetadata, count: int) -> list[Strategy]:
    """Reject malformed portfolios before assigning any strategies."""
    text = harbor.read_verified_file(archive.load_trial(metadata["id"]), metadata, OUTPUT)
    strategies = json.loads(text)
    if (
        not isinstance(strategies, list)
        or len(strategies) != count
        or any(not isinstance(s, str) or not s.strip() for s in strategies)
    ):
        raise ValueError(f"Expected {count} strategy strings in {metadata['id']}")
    return [Strategy(text, metadata["id"]) for text in strategies]
