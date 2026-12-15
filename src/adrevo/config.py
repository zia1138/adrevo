"""Read the two pieces of configuration used by an evolution run.

The project's get_adrevo_config() selects an ordered ladder of Harbor jobs.
Each YAML file describes one independent attempt. Adrevo controls when to
try each job and how many Ray workers can use it simultaneously.
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path

from harbor.cli.config_sources import load_config_source
from harbor.models.job.config import JobConfig


@dataclass(frozen=True)
class JobSpec:
    """One escalation rank. The filename also identifies its shared lease queue.

    Two files can use the same model with different time budgets. Each gets
    its own limit across Ray workers, independent of Harbor's job-local limits.
    """

    job_file: str
    max_concurrent_leases: int = 1000


@dataclass(frozen=True)
class AdrevoConfig:
    """Control the search across all Ray workers.

    Generation zero scores the initial task with nop. Each subsequent
    generation gives one worker a parent and up to one trial per job.
    A strict improvement ends the generation early. A tie or regression at
    the last job sends the search back along the global winner's ancestry.
    """

    # List inexpensive attempts first. All files travel with every task ZIP.
    job_ladder: tuple[JobSpec, ...] = (JobSpec("job.yaml"),)
    num_agent_workers: int = 4
    max_generations: int = 1  # Shared parent claims after nop, including stale claims.

    # The same score direction applies to promotion and the agent's instructions.
    maximize_combined_score: bool = True
    backtrack_steps: int = 1  # Parent links to follow, stopping at the seed.

    # Pair strategies[i] with pr_strategies[i]. Together with pr_no_strategy
    # these probabilities must sum to one. The defaults always omit the hint.
    strategies: tuple[str, ...] = ()
    pr_strategies: tuple[float, ...] = ()
    pr_no_strategy: float = 1.0

    # Request Harbor's history of edits in addition to the final artifacts.
    record_workspace: bool = True
    dl_evostate_freq: float = 30.0  # Seconds between driver checkpoints.
    # Workers use this interval both in the lease queue and while Harbor runs.
    preempt_poll_sec: float = 1.0
    # Allow Harbor this long to clean up after SIGTERM before sending SIGKILL.
    evaluator_termination_grace_sec: float = 30.0

    def is_better_score(self, score: float, reference: float) -> bool:
        """Apply the same strict comparison to parent, branch and global scores."""
        if self.maximize_combined_score:
            return score > reference
        return score < reference

    def sample_strategy(self) -> str | None:
        """Choose one optional hint for all trials on this parent claim."""
        return random.choices(
            (None, *self.strategies), weights=(self.pr_no_strategy, *self.pr_strategies)
        )[0]


def validate_adrevo(config: AdrevoConfig) -> None:
    """Reject invalid scheduler settings before launching the first trial."""
    if not isinstance(config, AdrevoConfig):
        raise TypeError("get_adrevo_config() must return an AdrevoConfig")
    if not config.job_ladder:
        raise ValueError("Provide at least one Harbor job in job_ladder")
    seen = set()
    for spec in config.job_ladder:
        if not isinstance(spec, JobSpec):
            raise TypeError("Each job_ladder entry must be a JobSpec")
        name = spec.job_file
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or Path(name).suffix.lower() not in {".yaml", ".yml"}
        ):
            raise ValueError("Each job_file must be a YAML filename in the task root")
        if name in seen:
            raise ValueError(f"Duplicate job file in ladder: {name}")
        seen.add(name)
        if type(spec.max_concurrent_leases) is not int or spec.max_concurrent_leases < 1:
            raise ValueError(f"{name} needs a positive integer max_concurrent_leases")
    if type(config.num_agent_workers) is not int or config.num_agent_workers < 1:
        raise ValueError("num_agent_workers must be a positive integer")
    if type(config.max_generations) is not int or config.max_generations < 0:
        raise ValueError("max_generations must be a nonnegative integer")
    if not isinstance(config.maximize_combined_score, bool):
        raise ValueError("maximize_combined_score must be a boolean")
    if type(config.backtrack_steps) is not int or config.backtrack_steps < 1:
        raise ValueError("backtrack_steps must be a positive integer")
    if not isinstance(config.record_workspace, bool):
        raise ValueError("record_workspace must be a boolean")
    if len(config.strategies) != len(config.pr_strategies):
        raise ValueError("Provide one probability per strategy")
    if any(not isinstance(s, str) or not s.strip() for s in config.strategies):
        raise ValueError("Strategies must be nonempty strings")
    weights = (config.pr_no_strategy, *config.pr_strategies)
    if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in weights):
        raise ValueError("Strategy probabilities must be between zero and one")
    if not math.isclose(sum(weights), 1.0):
        raise ValueError("Strategy probabilities including pr_no_strategy must sum to one")
    for name in ("dl_evostate_freq", "preempt_poll_sec", "evaluator_termination_grace_sec"):
        seconds = getattr(config, name)
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{name} must be a positive number of seconds")


def load_job_identities(
    task_dir: Path, ladder: tuple[JobSpec, ...]
) -> dict[str, tuple[str, str]]:
    """Check every rank before spending a generation and index its agent and model.

    Harbor validates the job settings. Adrevo needs a single score per lease,
    and compares scores only across jobs with the same evaluation settings.
    The worker always supplies the unpacked task path to Harbor.
    """
    identities = {}
    baseline = None
    for spec in ladder:
        path = task_dir / spec.job_file
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular Harbor job file: {path}")
        raw = load_config_source(path)
        if not isinstance(raw, dict) or not raw.get("agents"):
            raise ValueError(f"{path} must explicitly configure one agent")
        job = JobConfig.model_validate(raw)
        if len(job.agents) != 1 or job.n_samples != 1:
            raise ValueError(f"{path} must specify one agent and one sample")
        if (
            job.datasets or job.source_jobs or len(job.tasks) > 1
            or any(task.path != Path(".") or task.git_url for task in job.tasks)
        ):
            raise ValueError(f"{path} must target only the local task")
        if job.install_only or job.verifier.disable:
            raise ValueError(f"{path} must run verification")

        # Vary the agent's budget without changing how candidates are graded.
        evaluation = (
            job.verifier,
            job.verifier_timeout_multiplier or job.timeout_multiplier,
            job.environment,
        )
        if baseline is None:
            baseline = evaluation
        elif evaluation != baseline:
            raise ValueError(f"{path} must use the first job's verifier and environment")

        agent = job.agents[0]
        name = agent.name or agent.import_path
        if not name:
            raise ValueError(f"{path} needs an agent name or import_path")
        identities[spec.job_file] = (name, agent.model_name or name)
    return identities
