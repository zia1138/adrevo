"""Build standalone Harbor tasks without starting Ray or Harbor.

Each builder writes task/ under a fresh working directory. The caller adds
job.yaml alongside task/. These are the only two entries before execution.
The benchmark owns its verifier. Auxiliary tasks get a generated verifier
and only the inputs explicitly copied into environment/input/.
"""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from adrevo.config import AdrevoConfig, Tier
from adrevo.experiment import (
    TASK_ENTRIES, extract_artifact, extract_task, extract_tree, pack, read_metadata, read_text,
)
from adrevo.project import load_template


# The verifier and driver must agree on the file each task produces.
AUXILIARY_OUTPUTS = {
    "propose": "strategy.md",
    "negotiate": "strategy.md",
    "portfolio": "strategies.json",
    "distill": "AGENTS.md",
}


def auxiliary_timeout(config: AdrevoConfig, kind: str) -> float:
    """Choose the agent timeout for planning or distillation."""
    return config.distillation_seconds if kind == "distill" else config.coordination_seconds


def build_optimization_task(
    task: Path, initial: bytes, source: bytes | None, *,
    strategy: str, parent_score: float | None,
) -> None:
    """Build the scored task. The Dockerfile installs environment/app/ at /app.

    task/
        instruction.md       original objective, strategy and starting score
        task.toml            original benchmark configuration
        environment/
            Dockerfile       original build instructions
            app/             winning workspace or starter with optional AGENTS.md
        tests/               original trusted verifier
        solution/            original reference solution, when present
    """
    restore_task(task, initial, source)
    instruction = task / "instruction.md"
    target = (
        f"The verified starting score is {parent_score}."
        if parent_score is not None else "Start fresh."
    )
    instruction.write_text(instruction.read_text() + f"""

## Coordinated initial strategy

{strategy}

{target} Read AGENTS.md if present and optimize the original objective autonomously.
Run the local evaluator repeatedly, profile, experiment and change direction
when useful. The strategy is a starting hypothesis. Keep the evaluation criteria
fixed and submit your best locally valid implementation. Harbor will independently
validate and score the final submission.
""")


def build_proposal_task(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, image: str, timeout_sec: float,
) -> None:
    """Collect one independent hypothesis in /app/output/strategy.md.

    environment/input/
        objective.md
        app/
        recent-race/         optional evidence from the preceding race
    """
    prompt = """Read objective.md, the app/ workspace, any AGENTS.md and recent-race/
if present. Independently propose a promising engineering strategy. Briefly
explain the hypothesis, likely benefit and first experiment."""
    write_auxiliary_files(
        task, initial, source, evidence, kind="propose",
        image=image, timeout_sec=timeout_sec, prompt=prompt,
    )


def build_negotiation_task(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, image: str, timeout_sec: float, worker_id: int, proposals: list[str],
) -> None:
    """Collect a revised strategy in /app/output/strategy.md.

    environment/input/
        objective.md
        app/
        recent-race/         optional
        proposals.json       previous round keyed by zero-based worker ID
    """
    prompt = f"""You are worker {worker_id}. Read proposals.json for
the previous round of proposals from all workers. Read objective.md, app/
and recent-race/ if present for context.

Revise your own strategy to complement the others. When two proposals overlap,
the lower ID keeps its direction by default. The higher ID should diversify
unless replication is especially valuable. Return only your own proposal."""
    inputs = write_auxiliary_files(
        task, initial, source, evidence, kind="negotiate",
        image=image, timeout_sec=timeout_sec, prompt=prompt,
    )
    snapshot = dict(enumerate(proposals))
    (inputs / "proposals.json").write_text(json.dumps(snapshot, indent=2) + "\n")


def build_portfolio_task(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, image: str, timeout_sec: float, workers: list[dict],
) -> None:
    """Collect a JSON array in /app/output/strategies.json.

    environment/input/
        objective.md
        app/
        recent-race/         optional
        workers.json         ordered public descriptions of the optimizer slots
    """
    count = len(workers)
    prompt = f"""Read objective.md, app/, any AGENTS.md and recent-race/ if present.
Read workers.json for worker capabilities and output order. Propose {count}
complementary engineering strategies to maximize the team's best verified
improvement. Favor diversity unless replication looks more promising. Give
each worker a starting hypothesis and room to experiment.

Return a JSON array of exactly {count} nonempty strings in worker order.
Omit Markdown fences and any additional prose."""
    inputs = write_auxiliary_files(
        task, initial, source, evidence, kind="portfolio",
        image=image, timeout_sec=timeout_sec, prompt=prompt,
    )
    (inputs / "workers.json").write_text(json.dumps(workers, indent=2) + "\n")


def build_distillation_task(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, image: str, timeout_sec: float,
) -> None:
    """Collect guidance for fresh code in /app/output/AGENTS.md.

    environment/input/
        objective.md
        app/                 starter with any previous guidance
        history/
            outcomes.json
            <experiment-id>/ selected evidence from completed races
    """
    prompt = """Read objective.md, the starter workspace in app/, any prior
AGENTS.md and the archived experiments in history/. Write a self-contained AGENTS.md for
a new agent starting from the original code. Preserve useful prior knowledge.
Extract verified techniques, correctness invariants, failures, conditions,
bottlenecks and architectural limitations. Distinguish evidence from hypotheses.
Cite experiment IDs and include useful code snippets where justified.
An unfinished trial provides no verdict on its hypothesis."""
    write_auxiliary_files(
        task, initial, source, evidence, kind="distill",
        image=image, timeout_sec=timeout_sec, prompt=prompt,
    )


def write_auxiliary_files(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, kind: str, image: str, timeout_sec: float, prompt: str,
) -> Path:
    """Write the common scaffold and return the directory for extra inputs.

    task/
        instruction.md       inline prompt and output contract
        task.toml            agent and verifier timeouts
        environment/
            Dockerfile       generic image with /app/input and /app/output
            input/           snapshots for this trial only
        tests/test.sh        require a nonempty output file
    """
    output = AUXILIARY_OUTPUTS[kind]
    env = task / "environment"
    inputs = env / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(read_text(initial, "instruction.md"))
    restore_app(inputs / "app", initial, source)
    if evidence is not None:
        name = "history" if kind == "distill" else "recent-race"
        extract_tree(evidence, inputs / name)

    (env / "Dockerfile").write_text(f"""FROM {image}
WORKDIR /app
COPY input/ /app/input/
RUN mkdir -p /app/output
""")
    (task / "instruction.md").write_text(prompt.strip() + f"""

Input paths are relative to /app/input. Treat them as read-only data. Do not
implement the optimization or run the evaluator. Write your answer to
/app/output/{output}. The verifier checks that this file exists and is nonempty.
""")
    (task / "task.toml").write_text(f"""schema_version = "1.4"
[agent]
timeout_sec = {float(timeout_sec)}
[verifier]
timeout_sec = 30.0
""")
    test = task / "tests" / "test.sh"
    test.parent.mkdir()
    test.write_text(f"""#!/bin/sh
mkdir -p /logs/verifier
if [ -f /app/output/{output} ] && [ -s /app/output/{output} ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
""")
    test.chmod(0o755)

    return inputs


def build_auxiliary_task(
    task: Path, initial: bytes, source: bytes | None, evidence: bytes | None,
    *, kind: str, image: str, timeout_sec: float, worker_id: int,
    proposals: list[str] | None = None, workers: list[dict] | None = None,
) -> None:
    """Select the builder for this auxiliary trial."""
    if kind == "propose":
        build_proposal_task(task, initial, source, evidence, image=image, timeout_sec=timeout_sec)
    elif kind == "negotiate":
        if not proposals:
            raise ValueError("Negotiation needs one proposal per worker")
        build_negotiation_task(
            task, initial, source, evidence, image=image, timeout_sec=timeout_sec,
            worker_id=worker_id, proposals=proposals,
        )
    elif kind == "portfolio":
        if not workers:
            raise ValueError("Portfolio generation needs worker descriptions")
        build_portfolio_task(
            task, initial, source, evidence, image=image, timeout_sec=timeout_sec, workers=workers,
        )
    elif kind == "distill":
        build_distillation_task(task, initial, source, evidence, image=image, timeout_sec=timeout_sec)
    else:
        raise ValueError(f"Unknown auxiliary task kind {kind}")


def restore_task(task: Path, initial: bytes, source: bytes | None) -> None:
    """Always restore the Dockerfile and verifier from the original benchmark."""
    extract_task(initial, task)
    restore_app(task / "environment" / "app", initial, source)


def restore_app(app: Path, initial: bytes, source: bytes | None) -> None:
    """Give planners and optimizers the same code without a second staging task."""
    metadata = read_metadata(source) if source is not None else {}
    if metadata.get("kind") == "optimize":
        # Replace the entire workspace so deleted files stay deleted.
        if app.exists():
            shutil.rmtree(app)
        extract_artifact(source, "/app", app)
        if not any(app.iterdir()):
            raise ValueError(f"Missing workspace in {metadata['id']}")
        return

    if not app.exists():
        extract_tree(initial, app, Path("environment/app"))
    if source is not None:
        if metadata.get("kind") != "distill":
            raise ValueError("Expected an optimization or distillation experiment")
        path = f"{metadata['directory']}/artifacts/app/output/AGENTS.md"
        (app / "AGENTS.md").write_text(read_text(source, path))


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


def copy_snapshot(source: Path, dest: Path) -> None:
    """Do not follow agent-created links into the host filesystem."""
    if source.is_symlink():
        raise ValueError(f"Unexpected snapshot link at {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        def ignore(directory, names):
            return [name for name in names if (Path(directory) / name).is_symlink()]

        shutil.copytree(source, dest, ignore=ignore)
    else:
        shutil.copy2(source, dest)


def initial_snapshot(base_task: Path) -> bytes:
    """Freeze the starter files for this search."""
    with TemporaryDirectory() as directory:
        task = Path(directory)
        for name in TASK_ENTRIES:
            source = base_task / name
            if source.exists():
                copy_snapshot(source, task / name)
        write_nop_job(task)
        return pack(task)


def write_nop_job(task: Path) -> None:
    """Use Harbor's nop agent to evaluate a snapshot without editing the workspace."""
    settings = {
        "schema_version": 2, "tasks": [{"path": "./"}],
        "agents": [{"name": "nop"}], "retry": {"max_retries": 0},
    }
    (task / "job.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
