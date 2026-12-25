"""Follow named tier transitions while keeping one global race budget."""

from dataclasses import asdict

from adrevo.archive import Archive
from adrevo.config import AdrevoConfig
from adrevo.distillation import distill
from adrevo.race import race


def search(config: AdrevoConfig, *, verbose: bool = False) -> Archive:
    """Select code by score, then apply the tier's knowledge and restart policy."""
    archive = Archive(config)
    archive.save_summary()
    tiers = {tier.name: tier for tier in config.tiers}
    tier = tiers[config.start_tier]
    stagnation = 0  # Consecutive races without progress in this tier.

    for number in range(1, config.max_races + 1):
        if verbose:
            print(f"Race {number}, tier {tier.name}", flush=True)

        # Adopt the winning implementation and its guide. The first valid result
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

        # Record the triggering race before selecting notebooks for distillation.
        result["consecutive_failures"] = stagnation
        result["transition"] = asdict(action)
        archive.record_race(result)
        archive.save_summary()
        if verbose:
            print(f"{result['trigger']} in {tier.name} -> {action}", flush=True)

        # Learn from the just-completed experiments before discarding any code.
        if action.distill != "none":
            distill(archive, action.distill)
        if action.restart:
            archive.reset_implementation()
        if action.distill != "none" or action.restart:
            archive.save_summary()

        if action.tier != tier.name:
            stagnation = 0
        tier = tiers[action.tier]

    return archive
