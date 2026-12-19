"""Pair each strategy with the ID of its producing trial in worker order."""

from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo.archive import Archive
from adrevo.config import Tier
from adrevo.tarball import extract_trial_files, pack, write_json
from adrevo.negotiation import negotiate
from adrevo.portfolio import portfolio
from adrevo.proposal import propose


def build_recent_history(archive: Archive) -> bytes | None:
    """Pack /app/input/recent-race/ for every planner in the upcoming race.

    outcomes.json contains one race summary. Each trial ID has its
    own folder with the prompt, metadata and available Harbor outputs.
    Before the first race or after a restart, omit recent-race/ entirely.
    """
    recent_race = archive.recent_race
    if recent_race is None:
        return None

    with TemporaryDirectory(prefix="adrevo-recent-") as directory:
        root = Path(directory)
        write_json(root / "outcomes.json", {"races": [recent_race]})
        for trial_id, metadata in archive.trial_history.items():
            if metadata.get("race") != recent_race["number"]:
                continue
            extract_trial_files(
                archive.path(trial_id), root / trial_id, metadata.get("directory"),
                root_files=("instruction.md", "metadata.json"),
                trial_files=("agent/trajectory.json", "verifier/test-stdout.txt", "artifacts/"),
            )
        return pack(root)


def coordinate(archive: Archive, tier: Tier) -> list[tuple[str, str]]:
    """Use the same evidence for every peer round, including after a stalled race."""
    config = archive.config
    # Give planners the latest attempts and their outcomes. This keeps the
    # input small and lets them reconsider an approach that just failed.
    evidence = build_recent_history(archive)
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
