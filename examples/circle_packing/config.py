"""Small tiered search using the two Pi budgets and a mixed-agent tier."""

from datetime import datetime
from pathlib import Path

from adrevo.config import AdrevoConfig, Assignment, Tier, Transition


def get_adrevo_config() -> AdrevoConfig:
    """The driver stores the run locally and shares task inputs through Ray."""
    root = Path(__file__).resolve().parent
    cheap = root / "job.yaml"
    longer = root / "job-pi-long.yaml"
    codex = root / "job-codex.yaml"
    claude = root / "job-claude.yaml"
    return AdrevoConfig(
        base_task=root,
        auxiliary_image="circle-packing-pi:0.85.1",
        archive=Path.cwd() / datetime.now().strftime("results_%Y%m%d_%H%M%S") / root.name,
        start_tier="explore",
        tiers=(
            Tier(
                name="explore",
                assignments=(Assignment(cheap, 3),),
                race_seconds=600,
                grace_seconds=60,
                on_progress=Transition("explore"),
                # Try fresh guidance on the same code before changing workers.
                on_stagnation=(
                    Transition("explore", distill=True),
                    Transition("develop"),
                ),
            ),
            Tier(
                name="develop",
                assignments=(Assignment(cheap, 1), Assignment(longer, 2)),
                # Let cheaper workers exploit a new improvement.
                on_progress=Transition("explore"),
                on_stagnation=(Transition("frontier"),),
            ),
            Tier(
                name="frontier",
                assignments=(Assignment(codex, 1), Assignment(claude, 1)),
                on_progress=Transition("frontier"),
                on_stagnation=(Transition("explore", distill=True, restart=True),),
            ),
        ),
        distiller_yaml=longer,
        strategy_generator_yaml=longer,
        coordination="peer",
        score_key="combined_score",
        valid_key="valid",
        max_races=10,
    )
