"""Turn completed races into guidance for the next race.

Inputs under /app/input are objective.md, starter app/ with prior guidance
and history/ with outcomes.json and selected trial evidence from all races.
Harbor checks /app/output/AGENTS.md. The driver rejects blank guidance before
installing it over either the incumbent or the starter code.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import ray

from adrevo.archive import Archive
from adrevo.evidence import package_evidence
from adrevo.experiment import extract_tree, package_experiment, read_text, restore_app
from adrevo.harbor import (
    Cancellation, collect, execute, read_verified_file, write_dockerfile,
    write_file_verifier, write_instruction, write_job, write_task_config,
)
from adrevo.project import load_template

OUTPUT = "AGENTS.md"


def build_distillation(
    task: Path, initial: bytes, guidance: str | None, history: bytes,
    *, image: str, timeout_sec: float,
) -> None:
    """Collect guidance for the next race in /app/output/AGENTS.md.

    environment/input/
        objective.md
        app/                 starter with any previous guidance
        history/
            outcomes.json
            <experiment-id>/ selected evidence from completed races
    """
    inputs = task / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(read_text(initial, "instruction.md"))
    restore_app(inputs / "app", initial, None, guidance=guidance)
    extract_tree(history, inputs / "history")

    prompt = """Read objective.md, the starter workspace in app/, any prior
AGENTS.md and the archived experiments in history/. Write a self-contained AGENTS.md for
an agent continuing from the incumbent or starting from the original code. Preserve useful prior knowledge.
Extract verified techniques, correctness invariants, failures, conditions,
bottlenecks and architectural limitations. Distinguish evidence from hypotheses.
Cite experiment IDs and include useful code snippets where justified.
An unfinished trial provides no verdict on its hypothesis."""
    write_dockerfile(task, image)
    write_task_config(task, timeout_sec)
    write_instruction(task, prompt, output=OUTPUT)
    write_file_verifier(task, output=OUTPUT)


@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_distillation(
    initial: bytes, guidance: str | None, history: bytes,
    *, settings: dict, metadata: dict, image: str, timeout_sec: float, stop,
) -> tuple[bytes, dict]:
    """Build and run one distillation, then package it before cleanup."""
    with TemporaryDirectory(prefix="adrevo-distill-") as directory:
        root = Path(directory).resolve()
        build_distillation(
            root / "task", initial, guidance, history,
            image=image, timeout_sec=timeout_sec,
        )
        write_job(root, settings, timeout_sec=timeout_sec, artifacts=["/app/output"])
        execute(root, stop, metadata)
        return package_experiment(root, metadata), metadata


def read_distillation(archive: Archive, metadata: dict) -> str:
    """Keep only the verified guidance in memory. The trial stays archived."""
    return read_verified_file(archive.load(metadata["id"]), metadata, OUTPUT)


def distill(archive: Archive) -> None:
    """Advance guidance only after the required AGENTS.md passes validation."""
    template = archive.config.distiller_yaml
    metadata = archive.metadata("distill", template)
    metadata["races"] = [r["number"] for r in archive.races]
    # Look across tiers for techniques that worked repeatedly
    # and constraints that earlier agents discovered. Include losing trials
    # so future workers can avoid repeating expensive dead ends.
    history = package_evidence(archive, archive.races)
    stop = Cancellation.remote()
    submission = run_distillation.remote(
        archive.initial, archive.guidance, history,
        settings=load_template(template), metadata=metadata,
        image=archive.config.auxiliary_image,
        timeout_sec=archive.config.distillation_seconds, stop=stop,
    )
    [record] = collect(archive, stop, [submission])
    archive.guidance = read_distillation(archive, record)
    archive.guidance_id = record["id"]
