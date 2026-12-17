"""Campaign policy. Only the driver holds the archive and chooses which code survives."""

from pathlib import Path

from adrevo.archive import Archive
from adrevo.config import AdrevoConfig
from adrevo.distillation import distill
from adrevo.project import resolve_paths, validate_search
from adrevo.race import improves, race


def search(config: AdrevoConfig, *, verbose: bool = False) -> Archive:
    """Visit the configured tiers in order until the campaign or race budget runs out.

    A tier inherits knowledge from earlier tiers but starts with the original
    code. Losing races contribute evidence without replacing the incumbent.
    """
    config = resolve_paths(config, Path.cwd())
    validate_search(config)
    archive = Archive(config)
    archive.save_summary()

    for campaign in range(1, config.max_campaigns + 1):
        archive.campaign = campaign
        for tier in config.tiers:
            failures = 0
            while failures < tier.failed_races:
                if len(archive.races) >= config.max_races:
                    return archive
                if verbose:
                    number = len(archive.races) + 1
                    print(f"Campaign {campaign}, race {number}, tier {tier.name}", flush=True)

                winner = race(archive, tier)
                score = winner["score"] if winner else None
                promote = improves(score, archive.incumbent_score, tier)
                # A small global record may still miss this tier's minimum gain.
                new_best = score is not None and (
                    archive.best_score is None or score > archive.best_score
                )
                if winner and (promote or new_best):
                    archive.select(winner, promote=promote, new_best=new_best)

                failures = 0 if promote else failures + 1
                archive.save_summary()
                if verbose:
                    print(f"Winner {score}, consecutive failures {failures}", flush=True)

            # Distillation uses starter code and prior guidance, even on the final tier.
            archive.reset_tier()
            if verbose:
                print(f"Distilling {len(archive.races)} races into AGENTS.md", flush=True)
            distill(archive)
            archive.save_summary()
    return archive
