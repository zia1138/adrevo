"""Distill the full race history into AGENTS.md for the next fresh tier."""

from adrevo.archive import Archive
from adrevo.auxiliary import run_all
from adrevo.evidence import package_evidence


def distill(archive: Archive) -> None:
    """Advance guidance only after the required AGENTS.md passes validation."""
    template = archive.config.distiller_yaml
    metadata = archive.metadata("distill", template)
    metadata["races"] = [r["number"] for r in archive.races]
    # Look across tiers and campaigns for techniques that worked repeatedly
    # and constraints that earlier agents discovered. Include losing trials
    # so future workers can avoid repeating expensive dead ends.
    evidence = package_evidence(archive, archive.races)
    run_all(archive, [(template, metadata)], evidence)

    # Keep the complete trial for provenance. When a new tier begins,
    # restore_task copies only its AGENTS.md into the starter workspace.
    archive.guidance = archive.load(metadata["id"])
    archive.guidance_id = metadata["id"]
