"""One plan and one optimization per race using the same Pi model."""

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
                assignments=(Assignment(job, 2),),
                race_seconds=300,
                grace_seconds=5,
                on_progress=Transition("simple", distill='none'),
                on_stagnation=(Transition("simple", distill='race'),),
            ),
        ),
        # Stay in this tier and skip paid distillation on both progress and stalls.
        max_races=50,
    )
