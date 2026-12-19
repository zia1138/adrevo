"""Follow named tier transitions while keeping one global race budget."""

from dataclasses import asdict

from adrevo.archive import Archive
from adrevo.config import AdrevoConfig
from adrevo.distillation import distill
from adrevo.race import race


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

        # The first valid score after a restart counts as progress, even if
        # the previous implementation scored higher. The archive keeps both.
        result = race(archive, tier)
        action = None
        if result["improved"] and result["winner"] is not None:
            archive.promote(result["winner"])
            failures = 0
            step = 0
            action = tier.on_progress
            result["trigger"] = "progress"
        else:
            failures += 1
            if failures >= tier.failed_races:
                action = tier.on_stagnation[step]
                result["trigger"] = "stagnation"
                result["stagnation_step"] = step + 1
                # Self-loops advance the sequence, repeating its last action.
                step = min(step + 1, len(tier.on_stagnation) - 1)

        # Persist every decision before any paid distillation. Include the
        # triggering race in the history the distiller receives.
        result["consecutive_failures"] = failures
        result["transition"] = asdict(action) if action else None
        archive.record_race(result)
        archive.save_summary()

        if action is None:
            if verbose:
                print(f"Consecutive misses {failures}/{tier.failed_races}", flush=True)
            continue

        if verbose:
            print(f"{result.get('trigger')} in {tier.name} -> {action}", flush=True)

        # Distill first so a subsequent restart retains the new AGENTS.md.
        if action.distill:
            distill(archive)
        if action.restart:
            archive.reset_implementation()
        if action.distill or action.restart:
            archive.save_summary()

        failures = 0
        if action.tier != tier.name:
            step = 0
        tier = tiers[action.tier]

    return archive
