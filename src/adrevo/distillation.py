"""Distill the full race history into AGENTS.md for the next fresh tier."""

from adrevo.archive import Archive
from adrevo.auxiliary import auxiliary_request, run_all
from adrevo.evidence import package_evidence


DISTILLATION_PROMPT = """Read the objective, starter workspace in app/, any prior
AGENTS.md and the archived experiments. Write a self-contained AGENTS.md for
a new agent starting from the original code. Preserve useful prior knowledge.
Extract verified techniques, correctness invariants, failures, conditions,
bottlenecks and architectural limitations. Distinguish evidence from hypotheses.
Cite experiment IDs and include useful code snippets where justified.
An unfinished trial provides no verdict on its hypothesis."""


def distill(archive: Archive) -> None:
    """Advance guidance only after the required AGENTS.md passes validation."""
    template = archive.config.distiller_yaml
    metadata = archive.metadata("distill", template)
    metadata["races"] = [r["number"] for r in archive.races]
    request = auxiliary_request(archive, template, metadata, DISTILLATION_PROMPT, "AGENTS.md")
    evidence = package_evidence(archive, archive.races)
    run_all(archive, [request], evidence)
    archive.guidance = archive.load(metadata["id"])
    archive.guidance_id = metadata["id"]
