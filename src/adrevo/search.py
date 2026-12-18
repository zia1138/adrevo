"""Campaign policy. Only the driver holds the archive and chooses which code survives."""

from adrevo.archive import Archive
from adrevo.config import AdrevoConfig
from adrevo.distillation import distill
from adrevo.race import improves, race


def search(config: AdrevoConfig, *, verbose: bool = False) -> Archive:
    """Visit the configured tiers in order until the campaign or race budget runs out.

    The caller supplies a validated configuration with resolved paths.
    A tier inherits knowledge from earlier tiers but starts with the original
    code. Losing races contribute evidence without replacing the incumbent.
    """
    # 1. Freeze the original benchmark once. Every worker can then recover
    # the same objective, starter code and verifier throughout the search.
    archive = Archive(config)
    archive.save_summary()

    # 2. Visit tiers in the order chosen by the project. A later tier can
    # spend more on difficult problems. A new campaign gives the first tier
    # another attempt with everything distilled in previous campaigns.
    for campaign in range(1, config.max_campaigns + 1):
        archive.campaign = campaign
        for tier in config.tiers:
            failures = 0
            # 3. Keep racing while this mix of workers makes progress. The
            # global budget can cut a tier short before it reaches stagnation.
            while failures < tier.failed_races:
                if len(archive.races) >= config.max_races:
                    return archive
                if verbose:
                    number = len(archive.races) + 1
                    print(f"Campaign {campaign}, race {number}, tier {tier.name}", flush=True)

                # Each race tries several strategies from one starting point.
                # Even a losing race gives the next planners new evidence.
                winner = race(archive, tier)
                score = winner["score"] if winner else None

                # 4. Decide what to build on and what to keep as the answer.
                # A fresh tier can improve without beating a previous tier's best.
                promote = improves(score, archive.incumbent_score)
                new_best = improves(score, archive.best_score)
                if winner and (promote or new_best):
                    archive.select(winner, promote=promote, new_best=new_best)

                # Only consecutive misses end the tier. A promotion gives
                # the new implementation a full chance to improve again.
                failures = 0 if promote else failures + 1
                archive.save_summary()
                if verbose:
                    print(f"Winner {score}, consecutive failures {failures}", flush=True)

            # 5. Progress stalled. Reset the code before distillation so the
            # agent writes advice for someone starting from the original task.
            # Keep the global best and all trial evidence. Even the final tier
            # produces guidance that can be inspected after the run.
            archive.reset_tier()
            if verbose:
                print(f"Distilling {len(archive.races)} races into AGENTS.md", flush=True)
            distill(archive)
            archive.save_summary()
    return archive
