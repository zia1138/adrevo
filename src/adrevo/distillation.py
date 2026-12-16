"""Use a Harbor trial to transfer AGENTS.md into the next tier's fresh code."""

from pathlib import Path

from adrevo.harbor import HarborRunner
from adrevo.models import AuxiliaryRequest, Stage


DISTILLATION_PROMPT = """Read the objective, starter workspace in app/, any prior
AGENTS.md and the archived experiments. Write a self-contained AGENTS.md for
a new agent starting from the original code. Preserve useful prior knowledge.
Extract verified techniques, correctness invariants, failures, conditions,
bottlenecks and architectural limitations. Distinguish evidence from hypotheses.
Cite experiment IDs and include useful code snippets where justified.
An unfinished trial provides no verdict on its hypothesis."""


class HarborDistiller:
    """The distillation experiment itself is the durable guidance checkpoint."""

    def __init__(self, runner: HarborRunner):
        self.runner = runner

    def distill(self, prior: Path | None) -> Path:
        archive = self.runner.archive
        config = self.runner.config
        # Only evidence is included. Embedding prior tasks would recursively
        # duplicate all the history that went into their prompts.
        with archive.starting_task(None, prior) as task:
            history = task.parent / "history"
            archive.evidence(history)
            request = AuxiliaryRequest(
                job_yaml=config.distiller_yaml,
                prompt=DISTILLATION_PROMPT,
                inputs={
                    "objective.md": task / "instruction.md",
                    "app": task / "environment" / "app",
                    "history": history,
                },
                output="AGENTS.md",
                timeout_sec=config.distillation_seconds,
            )
            stage = Stage("distill", prior=prior)
            return self.runner.run(request, stage).experiment
