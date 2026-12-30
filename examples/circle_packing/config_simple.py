"""One Pi model plans, runs four optimizations and distills each race."""

from datetime import datetime
from pathlib import Path

from adrevo.config import AdrevoConfig, Assignment, Tier, Transition


def get_adrevo_config() -> AdrevoConfig:
    root = Path(__file__).resolve().parent
    job = root / "job.yaml"
    return AdrevoConfig(
        task=root,
        planner_job_yaml_path=job,
        distiller_job_yaml_path=job,
        archive=Path.cwd() / datetime.now().strftime("results_%Y%m%d_%H%M%S") / root.name,
        start_tier="simple",
        tiers=(
            Tier(
                name="simple",
                assignments=(Assignment(job, 4),),
                race_seconds=300,
                grace_seconds=5,
                on_progress=Transition("simple"),
                # Try new ideas twice, consolidate all findings on the third
                # miss, then restart without main.py and keep the updated notes.
                on_stagnation=(
                    Transition("simple", distill="race"),
                    Transition("simple", distill="race"),
                    Transition("simple", distill="history"),
                    Transition("simple", distill="history", restart=True),
                ),
            ),
        ),
        max_races=50,
    )
