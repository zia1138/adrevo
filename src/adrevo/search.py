"""The campaign policy. Each tier inherits AGENTS.md and starts with fresh code."""

from pathlib import Path

from adrevo.archive import Archive
from adrevo.config import AdrevoConfig, Tier
from adrevo.coordination import build_coordinator
from adrevo.distillation import HarborDistiller
from adrevo.harbor import HarborRunner
from adrevo.models import Candidate, RaceResult, RaceSpec, SearchResult
from adrevo.project import resolve_paths, validate_search
from adrevo.race import Race


class Search:
    """Run ordered tiers until the campaign or race budget is exhausted."""

    def __init__(self, config: AdrevoConfig, *, verbose: bool = False):
        self.config = resolve_paths(config, Path.cwd())
        validate_search(self.config)
        self.verbose = verbose
        self.archive = Archive(self.config.archive)
        self.runner = HarborRunner(self.config, self.archive)
        self.coordinator = build_coordinator(self.runner)
        self.distiller = HarborDistiller(self.runner)
        self.history: list[RaceResult] = []
        self.best: Candidate | None = None
        self.guidance: Path | None = None
        self.archive.initialize(self.config)

    @property
    def exhausted(self) -> bool:
        return len(self.history) >= self.config.max_races

    def run(self) -> SearchResult:
        """A completed tier always distills, including the final tier of a campaign."""
        self.archive.save_summary(self.result())
        for campaign in range(1, self.config.max_campaigns + 1):
            for tier in self.config.tiers:
                if self.exhausted:
                    return self.result()
                self.run_tier(tier, campaign)
        return self.result()

    def run_tier(self, tier: Tier, campaign: int) -> None:
        """Only a qualifying gain promotes the incumbent and clears stagnation."""
        incumbent = None
        recent = None
        failures = 0
        while failures < tier.failed_races:
            if self.exhausted:
                return
            number = len(self.history) + 1
            if self.verbose:
                print(f"Campaign {campaign}, race {number}, tier {tier.name}", flush=True)
            with self.archive.starting_task(incumbent, self.guidance) as task:
                spec = RaceSpec(number, campaign, tier, task, self.guidance, incumbent, recent)
                recent = Race(spec, self.runner, self.coordinator).run()
            self.record(recent)
            if recent.improved:
                incumbent = recent.winner
                failures = 0
            else:
                failures += 1
            if self.verbose:
                score = recent.winner.score if recent.winner else "no valid submission"
                print(f"Winner {score}, consecutive failures {failures}", flush=True)

        self.distill()

    def record(self, race: RaceResult) -> None:
        """Small gains below a tier's threshold still count toward the global best."""
        self.history.append(race)
        if race.winner and (self.best is None or race.winner.score > self.best.score):
            self.archive.publish_best(race.winner)
            self.best = race.winner
        self.archive.save_summary(self.result())

    def distill(self) -> None:
        """Advance only after Harbor returns a new AGENTS.md."""
        if self.verbose:
            print(f"Distilling {len(self.history)} races into AGENTS.md", flush=True)
        self.guidance = self.distiller.distill(self.guidance)
        self.archive.save_summary(self.result())

    def result(self) -> SearchResult:
        return SearchResult(self.best, self.guidance, self.archive.root, len(self.history))
