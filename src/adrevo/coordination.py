"""Pair each strategy with the ID of its producing experiment in worker order."""

import json

from adrevo.archive import Archive
from adrevo.auxiliary import run_all
from adrevo.config import Tier
from adrevo.evidence import package_evidence
from adrevo.tasks import worker_specs


def coordinate(archive: Archive, tier: Tier) -> list[tuple[str, str]]:
    """Use the same evidence for every peer round, including after a stalled race."""
    config = archive.config
    # Give planners the latest attempts and their outcomes. This keeps the
    # input small and lets them reconsider an approach that just failed.
    evidence = package_evidence(archive, [archive.recent]) if archive.recent else None
    if config.coordination == "centralized":
        # One planner sees the whole team and can assign complementary
        # strategies based on each slot's agent and model.
        return portfolio(archive, tier, evidence)

    # Independent and peer modes both let each worker form an initial idea
    # before seeing anyone else's proposal. Independent mode uses it directly.
    count = len(tier.workers())
    rounds = config.coordination_rounds if config.coordination == "peer" and count > 1 else 0

    proposals = propose(archive, tier, evidence)
    for round_no in range(rounds):
        # In peer mode, expose overlap before workers spend time implementing
        # the same idea. Freeze the proposals so every peer revises against
        # the same information, regardless of which one finishes first.
        snapshot = [text for text, _ in proposals]
        proposals = propose(archive, tier, evidence, round_no, snapshot)
    return proposals


def propose(
    archive: Archive, tier: Tier, evidence: bytes | None,
    round_no: int | None = None, proposals: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Each proposal or negotiation trial supplies one worker's strategy."""
    kind = "propose" if round_no is None else "negotiate"
    jobs = [
        (template, archive.metadata(kind, template, tier, slot, round_no))
        for slot, template in enumerate(tier.workers())
    ]
    texts = run_all(archive, jobs, evidence, proposals=proposals)
    return [(text, meta["id"]) for text, (_, meta) in zip(texts, jobs, strict=True)]


def portfolio(archive: Archive, tier: Tier, evidence: bytes | None) -> list[tuple[str, str]]:
    """One generator supplies all strategies, so every slot shares its experiment ID."""
    slots = worker_specs(tier)
    count = len(slots)
    template = archive.config.strategy_generator_yaml
    metadata = archive.metadata("portfolio", template, tier)
    [text] = run_all(archive, [(template, metadata)], evidence, workers=slots)
    strategies = json.loads(text)
    if (
        not isinstance(strategies, list)
        or len(strategies) != count
        or any(not isinstance(s, str) or not s.strip() for s in strategies)
    ):
        raise ValueError(f"Expected {count} strategy strings in {metadata['id']}")
    return [(strategy, metadata["id"]) for strategy in strategies]
