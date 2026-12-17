"""Small tiered search using the two Pi budgets and a final mixed-agent race."""

from datetime import datetime
from pathlib import Path

from adrevo.config import AdrevoConfig, Assignment, Tier


def get_adrevo_config() -> AdrevoConfig:
    """The driver stores the run locally and shares task inputs through Ray."""
    root = Path(__file__).resolve().parent
    cheap = root / "job.yaml"
    longer = root / "job-pi-long.yaml"
    codex = root / "job-codex.yaml"
    claude = root / "job-claude.yaml"
    return AdrevoConfig(
        base_task=root,
        archive=Path.cwd() / datetime.now().strftime("results_%Y%m%d_%H%M%S") / root.name,
        tiers=(
            Tier("explore", (Assignment(cheap, 3),), race_seconds=600, grace_seconds=60),
            Tier("develop", (Assignment(cheap, 1), Assignment(longer, 2))),
            Tier("frontier", (Assignment(codex, 1), Assignment(claude, 1))),
        ),
        distiller_yaml=longer,
        strategy_generator_yaml=longer,
        coordination="peer",
        score_key="combined_score",
        valid_key="valid",
        max_campaigns=1,
        max_races=10,
    )
