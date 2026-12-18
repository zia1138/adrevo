"""Follow named tier transitions while keeping one global race budget."""

from dataclasses import asdict

from adrevo.archive import Archive
from adrevo.config import AdrevoConfig
from adrevo.distillation import distill
from adrevo.race import improves, race


def search(config: AdrevoConfig, *, verbose: bool = False) -> Archive:
    """Race from the incumbent, then apply the configured response to the result."""
    archive = Archive(config)
    archive.save_summary()
    tiers = {tier.name: tier for tier in config.tiers}
    tier = tiers[config.start_tier]
    failures = 0  # Consecutive misses since progress or the last intervention.
    step = 0  # Next index in the current tier's stagnation sequence.

    for number in range(1, config.max_races + 1):
        if verbose:
            print(f"Race {number}, tier {tier.name}", flush=True)

        # A restart clears the incumbent. The first valid score then counts
        # as progress even if a previous implementation scored higher.
        winner = race(archive, tier)
        result = archive.races[-1]
        if winner is not None and result["improved"]:
            archive.promote(winner, new_best=improves(winner["score"], archive.best_score))
            failures = 0
            step = 0
            action = tier.on_progress
            result["trigger"] = "progress"
        else:
            failures += 1
            if failures < tier.failed_races:
                # Keep racing from the same code until the full streak of misses.
                result.update(consecutive_failures=failures, transition=None)
                archive.save_summary()
                if verbose:
                    print(f"Consecutive misses {failures}/{tier.failed_races}", flush=True)
                continue

            action = tier.on_stagnation[step]
            result["trigger"] = "stagnation"
            result["stagnation_step"] = step + 1
            # Self-loops try the next intervention, repeating the last one.
            step = min(step + 1, len(tier.on_stagnation) - 1)

        result["consecutive_failures"] = failures
        failures = 0
        # Save the decision before a paid distillation so the triggering
        # race survives even if the driver is interrupted during that trial.
        result["transition"] = asdict(action)
        archive.save_summary()
        if verbose:
            print(f"{result['trigger']} in {tier.name} -> {action}", flush=True)

        # Knowledge, implementation and worker group change independently.
        if action.distill:
            distill(archive)
            result["distillation_id"] = archive.guidance_id
        if action.restart:
            archive.reset_implementation()
        if action.tier != tier.name:
            step = 0
        tier = tiers[action.tier]
        if action.distill or action.restart:
            archive.save_summary()

    return archive
