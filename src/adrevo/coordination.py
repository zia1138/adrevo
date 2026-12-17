"""Pair each strategy with the ID of its producing experiment in worker order."""

import json

from adrevo.archive import Archive
from adrevo.auxiliary import auxiliary_request, run_all
from adrevo.config import Tier
from adrevo.evidence import package_evidence
from adrevo.project import load_template


def worker_specs(tier: Tier) -> list[dict]:
    """Expose model identities without handing job settings to the planner."""
    slots = []
    for i, path in enumerate(tier.workers()):
        agent = load_template(path)["agents"][0]
        slots.append({
            "worker_id": i, "job_config": path.name,
            "harness": agent.get("name") or agent.get("import_path"),
            "model": agent.get("model_name"),
        })
    return slots


def coordinate(archive: Archive, tier: Tier) -> list[tuple[str, str]]:
    """Use the same evidence for every peer round, including after a stalled race."""
    config = archive.config
    evidence = package_evidence(archive, [archive.recent]) if archive.recent else None
    if config.coordination == "centralized":
        return portfolio(archive, tier, evidence)

    prompt = """Read the objective, app workspace, any AGENTS.md and recent findings.
Independently propose a promising engineering strategy. Briefly explain the
hypothesis, likely benefit and first experiment."""
    count = len(tier.workers())
    prompts = [prompt] * count
    rounds = config.coordination_rounds if config.coordination == "peer" and count > 1 else 0

    # The initial proposals precede any negotiation rounds.
    proposals = propose(archive, tier, prompts, evidence)
    for round_no in range(rounds):
        snapshot = json.dumps({i: text for i, (text, _) in enumerate(proposals)}, indent=2)
        prompts = [
            f"""You are worker {i}. Review this snapshot of all proposals.

{snapshot}

Revise your own strategy to complement the others. When two proposals overlap,
the lower ID keeps its direction by default. The higher ID should diversify
unless replication is especially valuable. Return only your own proposal."""
            for i in range(count)
        ]
        proposals = propose(archive, tier, prompts, evidence, round_no)
    return proposals


def propose(
    archive: Archive, tier: Tier, prompts: list[str], evidence: bytes | None,
    round_no: int | None = None,
) -> list[tuple[str, str]]:
    """Each proposal or negotiation trial supplies one worker's strategy."""
    kind = "propose" if round_no is None else "negotiate"
    requests = []
    for slot, (template, prompt) in enumerate(zip(tier.workers(), prompts, strict=True)):
        metadata = archive.metadata(kind, template, tier, slot, round_no)
        requests.append(auxiliary_request(archive, template, metadata, prompt, "strategy.md"))
    texts = run_all(archive, requests, evidence)
    return [(text, req.metadata["id"]) for text, req in zip(texts, requests, strict=True)]


def portfolio(archive: Archive, tier: Tier, evidence: bytes | None) -> list[tuple[str, str]]:
    """One generator supplies all strategies, so every slot shares its experiment ID."""
    slots = worker_specs(tier)
    count = len(slots)
    prompt = f"""Read the objective, app workspace, any AGENTS.md and recent findings.
Propose {count} complementary engineering strategies to maximize the team's
best verified improvement. Consider worker capabilities and favor diversity
unless replication looks more promising. Give each worker a starting hypothesis
and room to experiment. Here are the worker slots in order.

{json.dumps(slots, indent=2)}

Return a JSON array of exactly {count} nonempty strings in that order.
Omit Markdown fences and any additional prose."""
    template = archive.config.strategy_generator_yaml
    metadata = archive.metadata("portfolio", template, tier)
    request = auxiliary_request(archive, template, metadata, prompt, "strategies.json")
    [text] = run_all(archive, [request], evidence)
    strategies = json.loads(text)
    if (
        not isinstance(strategies, list)
        or len(strategies) != count
        or any(not isinstance(s, str) or not s.strip() for s in strategies)
    ):
        raise ValueError(f"Expected {count} strategy strings in {metadata['id']}")
    return [(strategy, metadata["id"]) for strategy in strategies]
