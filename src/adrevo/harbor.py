"""Translate search requests into single-trial Harbor jobs on shared storage.

Only this module knows about Ray scheduling and Harbor subprocesses. Batch
completion order controls deadlines. Archived trials always follow slot order.
"""

import math
import signal
import subprocess
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import ray
import yaml
from harbor.models.trial.result import TrialResult

from adrevo.archive import Archive, copy_snapshot, workspace_artifacts
from adrevo.config import AdrevoConfig
from adrevo.project import load_template
from adrevo.models import AuxiliaryRequest, Candidate, HarborJob, OptimizationRequest, Response, Stage, Trial


def materialize_job(
    template: Path, task: Path, *, auxiliary_seconds: float | None = None
) -> Path:
    """Bind a reusable JobConfig to exactly one task and one sample.

    Auxiliary trials have their own time budget and output directory. For
    optimization, preserve any additional artifacts requested by the template.
    """
    work = task.parent
    job = load_template(template)
    if auxiliary_seconds is not None:
        # A long optimization override would otherwise outrank task.toml.
        job["agents"][0]["override_timeout_sec"] = float(auxiliary_seconds)
        job["agents"][0].pop("max_timeout_sec", None)
        job["agent_timeout_multiplier"] = 1.0
        job["verifier"] = {}
        job["verifier_timeout_multiplier"] = 1.0
        job["artifacts"] = ["/app/output"]
    else:
        artifacts = job.setdefault("artifacts", [])
        artifacts.extend(workspace_artifacts(task, artifacts))

    job.update(
        tasks=[{"path": str(task.resolve())}],
        datasets=[],
        job_name="trial",
        jobs_dir=str((work / "jobs").resolve()),
        n_samples=1,
        retry={"max_retries": 0},
    )
    path = work / "job.yaml"
    path.write_text(yaml.safe_dump(job, sort_keys=False))
    return path


def read_trial(work: Path, elapsed: float, code: int, interrupted: bool) -> Trial:
    """Keep incomplete runs for attribution, and rank only finished verifier results."""
    paths = list((work / "jobs" / "trial").glob("*/result.json"))
    if not paths:
        status = "interrupted" if interrupted else "missing_result"
        return Trial(None, None, status, elapsed, code, interrupted)
    if len(paths) != 1:
        raise ValueError(f"Expected one Harbor trial under {work}")
    path = paths[0]
    try:
        result = TrialResult.model_validate_json(path.read_text())
    except ValueError:
        return Trial(path.parent, None, "invalid_result", elapsed, code, interrupted)

    rewards = None
    if result.finished_at and result.reward_valid and result.verifier_result:
        # Nonfinite metrics cannot be written to the portable JSON index.
        # The original verifier output stays in the raw trial directory.
        rewards = {
            key: value for key, value in result.verifier_result.rewards.items()
            if math.isfinite(value)
        }
    model = result.agent_info.model_info
    cost = result.compute_token_cost_totals()[-1]
    workspace = path.parent / "artifacts" / "app"
    return Trial(
        workspace_valid=(
            workspace.is_dir() and workspace.resolve() == workspace
            and any(p.is_file() and not p.is_symlink() for p in workspace.rglob("*"))
        ),
        directory=path.parent,
        rewards=rewards,
        status="verified" if rewards is not None else "unverified",
        elapsed_sec=elapsed,
        exit_code=code,
        interrupted=interrupted,
        trial_id=str(result.id),
        agent=result.agent_info.name,
        model=model.name if model else None,
        cost_usd=cost if cost is not None and math.isfinite(cost) else None,
    )


@ray.remote(num_cpus=1, max_retries=0)
def run_trial(job_yaml: Path, stop: Path) -> Trial:
    """Signal only our own Harbor process and wait for its sandbox teardown."""
    if stop.exists():
        return Trial(None, None, "cancelled_before_start", 0.0)
    started = monotonic()
    interrupted = False
    process = subprocess.Popen(
        ["harbor", "run", "-c", str(job_yaml)],
        cwd=job_yaml.parent,
        start_new_session=True,
    )
    try:
        while process.poll() is None and not stop.exists():
            sleep(0.2)
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.send_signal(signal.SIGINT)
                interrupted = True
        process.wait()
    return read_trial(job_yaml.parent, monotonic() - started, process.returncode, interrupted)


class TrialBatch:
    """A group of concurrent trials with one shared cancellation signal."""

    def __init__(self, stop: Path, archive: Archive):
        self.archive = archive
        self.stop = stop
        self.refs = []
        self.pending = []
        self.trials: list[Trial] = []

    def submit(self, jobs: list[HarborJob]) -> None:
        for job in jobs:
            self.refs.append(run_trial.remote(job.yaml, self.stop))
        self.pending = self.refs.copy()

    def next_completed(self, timeout: float) -> Trial | None:
        """Return a staging result for early stopping, or None at the deadline."""
        ready, self.pending = ray.wait(self.pending, timeout=max(0, timeout))
        return ray.get(ready[0]) if ready else None

    def finish(self, jobs: list[HarborJob]) -> None:
        """Drain all slots before moving their outputs, even after an interruption."""
        self.stop.touch()
        if self.refs:
            ray.wait(self.refs, num_returns=len(self.refs))
        errors = []
        for job, ref in zip(jobs, self.refs):
            try:
                trial = ray.get(ref)
            except ray.exceptions.RayError as exc:
                errors.append(exc)
                trial = Trial(None, None, "worker_error", 0.0)
            self.trials.append(self.archive.save_trial(job, trial))
        if errors:
            raise errors[0]


class HarborRunner:
    """Prepare fresh tasks, run a batch, and expose only durable paths to callers."""

    def __init__(self, config: AdrevoConfig, archive: Archive):
        self.config = config
        self.archive = archive

    def prepare_optimization(self, request: OptimizationRequest, work: Path) -> Path:
        """Stage one isolated copy of the base task with the race's fixed inputs."""
        task = work / "task"
        start = request.race.incumbent

        copy_snapshot(request.race.task, task)
        instruction = task / "instruction.md"
        target = f"The verified starting score is {start.score}." if start else "Start fresh."
        instruction.write_text(instruction.read_text() + f"""

## Coordinated initial strategy

{request.strategy}

{target} Read AGENTS.md if present and optimize the original objective autonomously.
Run the local evaluator repeatedly, profile, experiment and change direction
when useful. The strategy is a starting hypothesis. Keep the evaluation criteria
fixed and submit your best locally valid implementation. Harbor will independently
validate and score the final submission.
""")
        return materialize_job(request.job_yaml, task)

    def prepare_auxiliary(self, request: AuxiliaryRequest, work: Path) -> Path:
        """Build a generic task whose verifier requires one nonempty text output."""
        output = request.output
        task = work / "task"
        env = task / "environment"
        (env / "input").mkdir(parents=True)
        for name, source in request.inputs.items():
            if source is not None:
                copy_snapshot(source, env / "input" / name)

        (env / "Dockerfile").write_text(f"""FROM {self.config.auxiliary_image}
WORKDIR /app
COPY input/ /app/input/
RUN mkdir -p /app/output
""")
        (task / "instruction.md").write_text(request.prompt.strip() + f"""

Read the snapshots in /app/input as data and leave them unchanged. Do not
implement the optimization or run the evaluator. Write your answer to
/app/output/{output}. The verifier checks that this file exists and is nonempty.
""")
        (task / "task.toml").write_text(f"""schema_version = "1.4"
[agent]
timeout_sec = {float(request.timeout_sec)}
[verifier]
timeout_sec = 30.0
""")
        test = task / "tests" / "test.sh"
        test.parent.mkdir()
        test.write_text(f"""#!/bin/sh
mkdir -p /logs/verifier
if [ -f /app/output/{output} ] && [ -s /app/output/{output} ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
""")
        test.chmod(0o755)
        return materialize_job(request.job_yaml, task, auxiliary_seconds=request.timeout_sec)

    @contextmanager
    def start_batch(
        self, requests: list[OptimizationRequest] | list[AuxiliaryRequest], stage: Stage
    ):
        """Materialize tasks on shared storage, then compress each with its results."""
        with TemporaryDirectory(dir=self.archive.root, prefix=".batch-") as directory:
            root = Path(directory)
            jobs = []
            for i, request in enumerate(requests):
                work = root / f"w{i:03d}"
                if isinstance(request, OptimizationRequest):
                    path = self.prepare_optimization(request, work)
                else:
                    path = self.prepare_auxiliary(request, work)
                job = self.archive.job(path, request.job_yaml, stage, i)
                job.metadata["coordination"] = self.config.coordination
                jobs.append(job)
            batch = TrialBatch(root / "STOP", self.archive)
            try:
                batch.submit(jobs)
                yield batch
            finally:
                batch.finish(jobs)

    def run_all(self, requests: list[AuxiliaryRequest], stage: Stage) -> list[Response]:
        """Read small text responses before cleanup. Keep the full trial in its tarball."""
        texts = []
        with self.start_batch(requests, stage) as batch:
            for request, trial in zip(requests, ray.get(batch.refs), strict=True):
                if not trial.rewards or trial.rewards.get("reward") != 1:
                    raise RuntimeError(f"{stage.kind} failed to produce {request.output}")
                path = trial.artifact("/app/output") / request.output
                if path.resolve() != path or not path.is_file():
                    raise ValueError(f"Missing or linked {request.output}")
                text = path.read_text()
                if not text.strip():
                    raise ValueError(f"Empty {request.output}")
                texts.append(text)
        return [
            Response(text, trial.experiment)
            for text, trial in zip(texts, batch.trials, strict=True)
        ]

    def run(self, request: AuxiliaryRequest, stage: Stage) -> Response:
        return self.run_all([request], stage)[0]

    def candidate(self, trial: Trial) -> Candidate | None:
        """Use a temporary reference only for early stopping, then the saved tarball."""
        if not trial.workspace_valid or not trial.rewards:
            return None
        if trial.rewards.get(self.config.valid_key) != 1:
            return None
        score = trial.rewards.get(self.config.score_key)
        if score is None or not math.isfinite(score):
            return None
        return Candidate(trial.experiment or trial.directory, float(score))
