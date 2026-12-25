"""Pair each strategy with the ID of its producing trial in worker order."""

from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.negotiation import negotiate
from adrevo.portfolio import portfolio
from adrevo.proposal import propose
from adrevo.records import Strategy


def coordinate(archive: Archive, tier: Tier) -> list[Strategy]:
    """Plan from the incumbent workspace, including its accumulated knowledge."""
    config = archive.config
    if config.coordination == "centralized":
        # One planner sees the whole team and can assign complementary
        # strategies based on each slot's agent and model.
        return portfolio(archive, tier)

    # Independent and peer modes both let each worker form an initial idea
    # before seeing anyone else's proposal. Independent mode uses it directly.
    count = len(tier.job_yaml_paths())
    rounds = config.coordination_rounds if config.coordination == "peer" and count > 1 else 0

    proposals = propose(archive, tier)
    for round_no in range(rounds):
        # In peer mode, expose overlap before workers spend time implementing
        # the same idea. Freeze the proposals so every peer revises against
        # the same information, regardless of which one finishes first.
        snapshot = [strategy.text for strategy in proposals]
        proposals = negotiate(archive, tier, round_no, snapshot)
    return proposals
