"""One proposal and one optimization per race using the same Pi model."""

from datetime import datetime
from pathlib import Path

from adrevo.config import AdrevoConfig, Assignment, Tier, Transition


def get_adrevo_config() -> AdrevoConfig:
    root = Path(__file__).resolve().parent
    job = root / "job.yaml"
    return AdrevoConfig(
        base_task=root,
        auxiliary_image="circle-packing-pi:0.85.1",
        archive=Path.cwd() / datetime.now().strftime("results_%Y%m%d_%H%M%S") / root.name,
        start_tier="simple",
        tiers=(
            Tier(
                name="simple",
                assignments=(Assignment(job, 1),),
                race_seconds=600,
                on_progress=Transition("simple"),
                on_stagnation=(Transition("simple"),),
            ),
        ),
        # Both transitions keep the current code and skip distillation.
        distiller_yaml=job,
        coordination="independent",
        score_key="combined_score",
        valid_key="valid",
        max_races=1,
    )
