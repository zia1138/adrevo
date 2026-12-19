"""Turn completed races into guidance for the next race.

Inputs under /app/input are objective.md, starter app/ with the active AGENTS.md
and history/ with outcomes.json and selected trial evidence from all races.
Harbor checks /app/output/AGENTS.md. The driver rejects blank guidance before
installing it over either the incumbent or the starter code.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo import harbor
from adrevo.archive import Archive
from adrevo.evidence import package_evidence
from adrevo.experiment import extract_tree, package_experiment, read_text, with_agents_md
from adrevo.project import load_template

OUTPUT = "AGENTS.md"


def build_distillation(
    root: Path, snapshot: bytes, history: bytes,
    *, image: str, timeout_sec: float,
) -> None:
    """Collect guidance for the next race in /app/output/AGENTS.md.

    environment/input/
        objective.md
        app/                 starter code with the active AGENTS.md, if present
        history/
            outcomes.json
            <experiment-id>/ selected evidence from completed races
    """
    inputs = root / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(read_text(snapshot, "instruction.md"))
    extract_tree(snapshot, inputs / "app", Path("environment/app"))
    extract_tree(history, inputs / "history")

    prompt = """Read objective.md, the starter workspace in app/, any prior
AGENTS.md and the archived experiments in history/. Write a self-contained AGENTS.md for
an agent continuing from the incumbent or starting from the original code. Preserve useful prior knowledge.
Extract verified techniques, correctness invariants, failures, conditions,
bottlenecks and architectural limitations. Distinguish evidence from hypotheses.
Cite experiment IDs and include useful code snippets where justified.
An unfinished trial provides no verdict on its hypothesis."""
    harbor.write_dockerfile(root, image)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_instruction(root, prompt, output=OUTPUT)
    harbor.write_file_verifier(root, output=OUTPUT)


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_distillation(
    snapshot: bytes, history: bytes,
    *, settings: dict, metadata: dict, image: str, timeout_sec: float, stop,
) -> tuple[bytes, dict]:
    """Build and run one distillation, then package it before cleanup."""
    with TemporaryDirectory(prefix="adrevo-distill-") as directory:
        root = Path(directory).resolve()
        build_distillation(
            root, snapshot, history,
            image=image, timeout_sec=timeout_sec,
        )
        harbor.write_job(root, settings, timeout_sec=timeout_sec, artifacts=["/app/output"])
        harbor.execute(root, stop, metadata)
        return package_experiment(root, metadata), metadata


def read_distillation(archive: Archive, metadata: dict) -> str:
    """Validate the archived answer before changing the active task."""
    return harbor.read_verified_file(archive.load(metadata["id"]), metadata, OUTPUT)


def distill(archive: Archive) -> str:
    """Install the verified AGENTS.md and return the trial ID for the race log."""
    template = archive.config.distiller_yaml
    metadata = archive.metadata("distill", template)
    metadata["races"] = [r["number"] for r in archive.races]
    # Look across tiers for techniques that worked repeatedly
    # and constraints that earlier agents discovered. Include losing trials
    # so future workers can avoid repeating expensive dead ends.
    history = package_evidence(archive, archive.races)
    stop = harbor.Cancellation.remote()
    submission = run_distillation.remote(
        archive.starter_snapshot(), history,
        settings=load_template(template), metadata=metadata,
        image=archive.config.auxiliary_image,
        timeout_sec=archive.config.distillation_seconds, stop=stop,
    )
    [record] = harbor.collect(archive, stop, [submission])
    # Update only the next task. Its scored parent and the global best stay intact.
    text = read_distillation(archive, record)
    archive.incumbent = with_agents_md(archive.incumbent, text.encode())
    return record["id"]
