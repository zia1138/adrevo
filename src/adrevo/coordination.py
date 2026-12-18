"""Pair each strategy with the ID of its producing experiment in worker order."""

from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.evidence import package_evidence
from adrevo.negotiation import negotiate
from adrevo.portfolio import portfolio
from adrevo.proposal import propose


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
        proposals = negotiate(archive, tier, evidence, round_no, snapshot)
    return proposals
