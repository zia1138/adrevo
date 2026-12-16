"""Interchangeable strategy policies. Slot order stays fixed for the entire race."""

import json
from pathlib import Path
from typing import Protocol

from adrevo.archive import Archive, worker_specs
from adrevo.harbor import HarborRunner
from adrevo.models import AuxiliaryRequest, RaceSpec, Stage


class Coordinator(Protocol):
    """Assign one initial hypothesis to each worker in tier order."""

    def generate(self, race: RaceSpec) -> list[str]: ...


def proposal_inputs(race: RaceSpec, archive: Archive) -> dict[str, Path]:
    """Limit proposals to current knowledge and the latest race within this tier."""
    inputs = {
        "objective.md": race.task / "instruction.md",
        "app": race.task / "environment" / "app",
    }
    if race.recent:
        evidence = race.task.parent / "recent-race"
        if not evidence.exists():
            archive.evidence(evidence, race.recent.number)
        inputs["recent-race"] = evidence
    return inputs


class IndependentCoordinator:
    """Ask each optimizer's agent to propose its own strategy in a fresh task."""

    def __init__(self, runner: HarborRunner):
        self.runner = runner

    def generate(self, race: RaceSpec) -> list[str]:
        prompt = """Read the objective, app workspace, any AGENTS.md and recent findings.
Independently propose a promising engineering strategy. Briefly explain the
hypothesis, likely benefit and first experiment."""
        return self.propose(race, Stage("propose", race), [prompt] * len(race.tier.workers()))

    def propose(self, race: RaceSpec, stage: Stage, prompts: list[str]) -> list[str]:
        """Wait for every response before any later round can see it."""
        inputs = proposal_inputs(race, self.runner.archive)
        requests = [
            AuxiliaryRequest(
                job_yaml=job, prompt=prompt, inputs=inputs, output="strategy.md",
                timeout_sec=self.runner.config.coordination_seconds,
            )
            for job, prompt in zip(race.tier.workers(), prompts, strict=True)
        ]
        return [response.text for response in self.runner.run_all(requests, stage)]


class PeerCoordinator(IndependentCoordinator):
    """Start independently, then negotiate against simultaneous snapshots."""

    def generate(self, race: RaceSpec) -> list[str]:
        strategies = super().generate(race)
        if len(strategies) == 1:
            return strategies

        for round_no in range(self.runner.config.coordination_rounds):
            snapshot = json.dumps(dict(enumerate(strategies)), indent=2)
            prompts = [
                f"""You are worker {i}. Review this snapshot of all proposals.

{snapshot}

Revise your own strategy to complement the others. When two proposals overlap,
the lower ID keeps its direction by default. The higher ID should diversify
unless replication is especially valuable. Return only your own proposal."""
                for i in range(len(strategies))
            ]
            strategies = self.propose(race, Stage("negotiate", race, round_no), prompts)
        return strategies


class CentralizedCoordinator:
    """A single generator trial supplies the whole portfolio in worker order."""

    def __init__(self, runner: HarborRunner):
        self.runner = runner

    def generate(self, race: RaceSpec) -> list[str]:
        slots = worker_specs(race.tier)
        count = len(slots)
        prompt = f"""Read the objective, app workspace, any AGENTS.md and recent findings.
Propose {count} complementary engineering strategies to maximize the team's
best verified improvement. Consider worker capabilities and favor diversity
unless replication looks more promising. Give each worker a starting hypothesis
and room to experiment. Here are the worker slots in order.

{json.dumps(slots, indent=2)}

Return a JSON array of exactly {count} nonempty strings in that order.
Omit Markdown fences and any additional prose."""
        request = AuxiliaryRequest(
            job_yaml=self.runner.config.strategy_generator_yaml,
            prompt=prompt,
            inputs=proposal_inputs(race, self.runner.archive),
            output="strategies.json",
            timeout_sec=self.runner.config.coordination_seconds,
        )
        response = self.runner.run(request, Stage("portfolio", race))
        strategies = json.loads(response.text)
        if (
            not isinstance(strategies, list)
            or len(strategies) != count
            or any(not isinstance(s, str) or not s.strip() for s in strategies)
        ):
            raise ValueError(f"Expected {count} strategy strings in {response.experiment}")
        return strategies


def build_coordinator(runner: HarborRunner) -> Coordinator:
    """Choose the policy once for all tiers and campaigns."""
    policies = {
        "independent": IndependentCoordinator,
        "peer": PeerCoordinator,
        "centralized": CentralizedCoordinator,
    }
    return policies[runner.config.coordination](runner)
