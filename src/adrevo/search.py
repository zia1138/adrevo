"""Run a tiered search over reusable Harbor task snapshots.

The driver keeps the starter task (initial_snapshot) and the next race's
inputs (incumbent_snapshot) in memory. global_best.tar.gz preserves the highest
scoring implementation across all tiers and restarts.

Each race starts with a plan and a set of optimizers working from the
same snapshot. The driver ranks their archived results, then applies the
tier's transition policy to the implementation and accumulated knowledge.

Starts and restarts are unscored. The first valid winner establishes the
incumbent score. Restarts preserve the latest knowledge and global best.
"""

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

    while archive.next_race_number <= config.max_races:
        # 1. Plan and optimize from the current incumbent.
        number = archive.next_race_number
        logger.info(
            "Race {}/{} | tier {} | incumbent {} | incumbent score {} | global best score {}",
            number, config.max_races, tier.name, archive.incumbent_id or "starter",
            archive.incumbent_score, archive.global_best_score,
        )
        result = race(archive, tier)

        # 2. Promote an improvement or advance the stagnation policy.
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

        # 3. Record the race and transition so distillation can see this race.
        result["consecutive_failures"] = stagnation
        result["transition"] = asdict(action)
        archive.race_history.append(result)
        archive.save_summary()
        logger.info(
            "Race {} | {} | winner {} | winner score {} | global best score {} | consecutive misses {} | "
            "tier {} -> {} | distill {} | restart {}",
            number, result["trigger"], result["winner"] or "none", result["score"],
            archive.global_best_score, stagnation, tier.name, action.tier, action.distill, action.restart,
        )

        # 4. Distill before a restart so the starter files inherit the latest knowledge.
        if action.distill != "none":
            distill(archive, action.distill)
        if action.restart:
            archive.reset_implementation()
            logger.info("Restored starter files with current knowledge and cleared the incumbent score")
        if action.distill != "none" or action.restart:
            archive.save_summary()

        # 5. A fresh implementation starts at the first stagnation step, even
        # when the same tier handles the next race.
        if action.restart or action.tier != tier.name:
            stagnation = 0
        tier = tiers[action.tier]

    logger.info(
        "Search complete | races {} | global best job {} | global best score {}",
        len(archive.race_history), archive.global_best_id, archive.global_best_score,
    )
    return archive
