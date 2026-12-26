"""Follow named tier transitions while keeping one global race budget."""

from dataclasses import asdict

from loguru import logger

from adrevo.archive import Archive
from adrevo.config import AdrevoConfig
from adrevo.distiller import distill
from adrevo.race import race


def search(config: AdrevoConfig, *, verbose: bool = False) -> Archive:
    """Select code by score, then apply the tier's knowledge and restart policy."""
    logger.info("Saving the initial task snapshot to {}", config.archive / "initial.tar.gz")
    archive = Archive(config)
    archive.save_summary()
    tiers = {tier.name: tier for tier in config.tiers}
    tier = tiers[config.start_tier]
    stagnation = 0  # Consecutive races without progress in this tier.
    if verbose:
        logger.info(
            "Planner {} | distiller {}",
            config.planner_job_yaml_path, config.distiller_job_yaml_path,
        )
        for group in config.tiers:
            logger.info(
                "Tier {} | {} | budget {}s | policy {} | grace {}s",
                group.name, ", ".join(f"{a.copies} x {a.job_yaml_path.name}" for a in group.assignments),
                group.race_seconds, group.stop_policy, group.grace_seconds,
            )

    for number in range(1, config.max_races + 1):
        logger.info(
            "Race {}/{} | tier {} | incumbent {} | score {} | global best {}",
            number, config.max_races, tier.name, archive.incumbent_id or "starter",
            archive.incumbent_score, archive.best_score,
        )

        # Adopt the winning implementation and its knowledge. The first valid result
        # after a restart establishes a new baseline even below the global best.
        result = race(archive, tier)
        if result["improved"] and result["winner"] is not None:
            archive.promote(result["winner"])
            stagnation = 0
            action = tier.on_progress
            result["trigger"] = "progress"
        else:
            # A miss keeps the implementation. Repeat the last intervention
            # once we have exhausted the ordered actions for this tier.
            stagnation += 1
            step = min(stagnation, len(tier.on_stagnation))
            action = tier.on_stagnation[step - 1]
            result["trigger"] = "stagnation"
            result["stagnation_step"] = step

        # Record the triggering race before selecting evidence for distillation.
        result["consecutive_failures"] = stagnation
        result["transition"] = asdict(action)
        archive.record_race(result)
        archive.save_summary()
        logger.info(
            "Race {} | {} | winner {} | score {} | best {} | consecutive misses {} | "
            "tier {} -> {} | distill {} | restart {}",
            number, result["trigger"], result["winner"] or "none", result["score"],
            archive.best_score, stagnation, tier.name, action.tier, action.distill, action.restart,
        )

        # Learn from the just-completed experiments before discarding any code.
        if action.distill != "none":
            distill(archive, action.distill)
        if action.restart:
            archive.reset_implementation()
            logger.info("Restored starter code with current knowledge and cleared the incumbent score")
        if action.distill != "none" or action.restart:
            archive.save_summary()

        if action.tier != tier.name:
            stagnation = 0
        tier = tiers[action.tier]

    logger.info(
        "Search complete | races {} | best job {} | score {}",
        len(archive.race_history), archive.best_id, archive.best_score,
    )
    return archive
