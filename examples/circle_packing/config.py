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
                    Transition("explore", distill="race"),
                    Transition("develop", distill="race"),
                ),
            ),
            Tier(
                name="develop",
                assignments=(Assignment(cheap, 1), Assignment(longer, 2)),
                # Let cheaper workers exploit a new improvement.
                on_progress=Transition("explore"),
                on_stagnation=(
                    Transition("develop", distill="race"),
                    Transition("frontier", distill="race"),
                ),
            ),
            Tier(
                name="frontier",
                assignments=(Assignment(codex, 1), Assignment(claude, 1)),
                on_progress=Transition("develop"),
                # Try broader knowledge on the current code before starting over.
                on_stagnation=(
                    Transition("frontier", distill="race"),
                    Transition("frontier", distill="history"),
                    Transition("explore", distill="history", restart=True),
                ),
            ),
        ),
        distiller_job_yaml_path=longer,
        strategy_generator_job_yaml_path=longer,
        coordination="peer",
        max_races=10,
    )
