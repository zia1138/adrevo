"""Build and run Harbor jobs, then retrieve worker results without persisting them."""

import math
import os
import signal
import subprocess
from collections.abc import Generator, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import ray
import yaml
from harbor.constants import MAIN_SERVICE_NAME
from harbor.models.job.config import JobConfig
from harbor.models.task import artifacts as harbor_artifacts
from harbor.models.task.config import TaskConfig
from harbor.models.trial.result import TrialResult

from adrevo import tarball
from adrevo.records import TrialMetadata


def validate_base_task(root: Path) -> None:
    """Check the benchmark layout, task schema and /app artifact mapping."""
    if not (root / "environment/app").is_dir():
        raise ValueError("Place the initial workspace in environment/app/")
    for name in ("instruction.md", "task.toml", "environment/Dockerfile", "tests/test.sh"):
        if not (root / name).is_file():
            raise ValueError(f"Missing base task file {root / name}")

    # Every optimizer and nop snapshot relies on the same collected workspace.
    path = root / "task.toml"
    config = TaskConfig.model_validate_toml(path.read_text())
    for artifact in harbor_artifacts.normalize_artifact_entries(config.artifacts):
        if harbor_artifacts.effective_artifact_service(artifact) != MAIN_SERVICE_NAME:
            continue
        if artifact.source.rstrip("/") == "/app":
            if artifact.destination not in (None, "app"):
                raise ValueError(f"{path} must collect /app at artifacts/app")
            return
    raise ValueError(f'{path} must declare [[artifacts]] with source = "/app"')


def validate_job(path: Path) -> None:
    """Ask Harbor to parse the template and require a fresh trial with verification."""
    job = JobConfig.model_validate(load_template(path))
    if job.verifier.disable or job.install_only or job.source_jobs:
        raise ValueError(f"{path} must run an agent and verifier in a new trial")


def write_auxiliary_dockerfile(root: Path) -> None:
    """Write the same Dockerfile for every planning and distillation trial.

    Keep the input COPY last so changes to the objective, workspace or history
    invalidate only that layer. Trials on the same Docker builder can then
    reuse the cached Python and Pi installations without a separate image tag.

    The unpinned npm install fetches the latest Pi when that layer is built.
    A new Pi release alone does not invalidate the cache. write_auxiliary_job
    sets skip_install for Pi so Harbor uses the cached installation.
    """
    (root / "environment" / "Dockerfile").write_text("""\
FROM node:24-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
RUN useradd --create-home --shell /bin/bash agent
# Keep Pi on the system PATH so root never needs the agent's bin directory.
RUN npm install -g --ignore-scripts @earendil-works/pi-coding-agent

WORKDIR /app
RUN mkdir -p /app/output && chown agent:agent /app /app/output

USER agent
RUN uv python install 3.13
# Harbor's Pi adapter sources this file even when Node is already on PATH.
RUN mkdir -p ~/.nvm && touch ~/.nvm/nvm.sh && pi --version

# Only the final layer depends on the objective, workspace and history.
USER root
COPY --chown=agent:agent input/ /app/input/
""")


def prepare_auxiliary_inputs(root: Path, snapshot: bytes) -> Path:
    """Stage the objective and workspace under /app/input for task-specific additions."""
    inputs = root / "environment" / "input"
    inputs.mkdir(parents=True)
    (inputs / "objective.md").write_text(tarball.read_text(snapshot, "instruction.md"))
    tarball.extract_tree(snapshot, inputs / "app", Path("environment/app"))
    return inputs


def write_instruction(root: Path, prompt: str, *, output: str) -> None:
    """Tell the agent where to read inputs and write its answer."""
    (root / "instruction.md").write_text(prompt.strip() + f"""

Input paths are relative to /app/input. Treat them as read-only data. Do not
implement the optimization or run the evaluator. Write your answer to
/app/output/{output}. The verifier checks that this file exists and is nonempty.
""")


def write_task_config(root: Path, timeout_sec: float) -> None:
    """Use the auxiliary image's accounts regardless of the benchmark's users."""
    (root / "task.toml").write_text(f"""schema_version = "1.4"

[agent]
user = "agent"
timeout_sec = {float(timeout_sec)}

[verifier]
user = "root"
timeout_sec = 30.0
""")


def write_file_verifier(root: Path, *, output: str) -> None:
    """Check for a nonempty file. The driver validates the contents."""
    test = root / "tests" / "test.sh"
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


@contextmanager
def temp_dir(prefix: str | None = None) -> Generator[Path]:
    """Yield a resolved working directory, persisting under ADREVO_DEBUG_DIR if set."""
    debug_root = os.environ.get("ADREVO_DEBUG_DIR")
    if debug_root:
        debug_path = Path(debug_root).resolve()
        debug_path.mkdir(parents=True, exist_ok=True)
        dir_arg: str | None = str(debug_path)
    else:
        dir_arg = None

    with TemporaryDirectory(prefix=prefix, dir=dir_arg, delete=not debug_root) as directory:
        yield Path(directory).resolve()


def read_verified_file(data: bytes, metadata: TrialMetadata, output: str) -> str:
    """Read a verified answer from the archived Harbor artifacts."""
    rewards = metadata.get("rewards") or {}
    if rewards.get("reward") != 1:
        raise RuntimeError(f"{metadata['id']} failed to produce {output}")
    directory = metadata.get("harbor_trial_dir")
    if not directory:
        raise ValueError(f"Missing Harbor output directory for {metadata['id']}")
    path = f"{directory}/artifacts/app/output/{output}"
    text = tarball.read_text(data, path)
    if not text.strip():
        raise ValueError(f"Empty {output} in {metadata['id']}")
    return text


def load_template(path: Path) -> dict:
    """Read a Harbor v2 job with exactly one agent from the project."""
    job = yaml.safe_load(path.read_text())
    if not isinstance(job, dict) or job.get("schema_version") != 2:
        raise ValueError(f"{path} must be a Harbor v2 job")
    agents = job.get("agents")
    if not isinstance(agents, list) or len(agents) != 1 or not isinstance(agents[0], dict):
        raise ValueError(f"{path} must define exactly one agent")
    if not (agents[0].get("name") or agents[0].get("import_path")):
        raise ValueError(f"{path} needs an agent name or import_path")
    return job


def load_agent(path: Path) -> dict:
    """Select the project's single agent without sending the entire job to Ray."""
    return load_template(path)["agents"][0]


def write_optimization_job(root: Path, settings: dict) -> None:
    """Keep the benchmark job's environment, verifier, artifacts and agent settings."""
    _write_trial_job(root, settings.copy())


def write_auxiliary_job(root: Path, agent: dict) -> None:
    """Build a fresh planning or distillation job from the selected agent.

    The generated task.toml sets the agent and verifier timeouts. Copy only
    harness and inference settings so benchmark limits, mounts, trajectories
    and artifact rules cannot override the auxiliary task's execution.
    """
    fields = (
        "name", "import_path", "model_name", "base_url", "model_api_format",
        "model_api_key_name", "skip_model_parsing", "env",
    )
    harness = {key: agent[key] for key in fields if key in agent}
    kwargs = agent.get("kwargs", {}).copy()
    # Only Pi is preinstalled in the auxiliary Dockerfile. Other harnesses
    # may need installation even if the benchmark image already provides them.
    kwargs.pop("skip_install", None)
    if harness.get("name") == "pi":
        kwargs["skip_install"] = True
    if kwargs:
        harness["kwargs"] = kwargs

    _write_trial_job(root, {
        "schema_version": 2,
        "agents": [harness],
        "environment": {"type": "docker"},
        "verifier": {"disable": False},
        "artifacts": ["/app/output"],
    })


def write_verification_job(root: Path) -> None:
    """Run a layout check without using any project agent or model settings."""
    _write_trial_job(root, {"schema_version": 2, "agents": [{"name": "nop"}]})


def _write_trial_job(root: Path, settings: dict) -> None:
    """Bind one Harbor invocation to its private task and results directory."""
    settings.update(
        tasks=[{"path": str(root)}], datasets=[], job_name="trial",
        jobs_dir=str(root / "jobs"), n_samples=1, retry={"max_retries": 0},
    )
    (root / "job.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))


@ray.remote(num_cpus=0)
class Cancellation:
    """One signal per optimization race, reachable even when workers occupy all Ray CPUs."""

    def __init__(self):
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def is_set(self) -> bool:
        return self.cancelled


def cancel_race(stop) -> None:
    """Signal every optimizer before the driver starts fetching tarballs."""
    ray.get(stop.cancel.remote())


def _run_harbor(job_yaml: Path, metadata: TrialMetadata, stop) -> None:
    """Record the Harbor process lifetime, including teardown after cancellation.

    A pre-launch cancellation sets status to "cancelled_before_start" and
    leaves elapsed_sec at 0, exit_code at None and interrupted at False.
    Otherwise read_result determines status from the trial's result.json.
    """
    metadata["elapsed_sec"] = 0.0
    metadata["interrupted"] = False
    metadata["exit_code"] = None
    if stop is not None and ray.get(stop.is_set.remote()):
        metadata["status"] = "cancelled_before_start"
        return
    started = monotonic()
    interrupted = False
    process = subprocess.Popen(
        ["harbor", "run", "-c", str(job_yaml)],
        cwd=job_yaml.parent,
        start_new_session=True,
    )
    try:
        if stop is None:
            process.wait()
        else:
            while process.poll() is None and not ray.get(stop.is_set.remote()):
                sleep(0.2)
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.send_signal(signal.SIGINT)
                interrupted = True
        process.wait()
    metadata["elapsed_sec"] = monotonic() - started
    metadata["exit_code"] = process.returncode
    metadata["interrupted"] = interrupted


def read_result(jobs: Path, metadata: TrialMetadata) -> None:
    """Translate Harbor's result.json into the trial fields listed in execute.

    Possible values of metadata["status"] after this step:
        cancelled_before_start: The worker skipped launching Harbor.
        interrupted: The worker requested interruption and found no result.
        missing_result: No result appeared after a normal launch.
        invalid_result: Harbor's TrialResult could not parse the result.
        unverified: The result parsed but lacked a finished, valid verifier result.
        verified: The verifier reported rewards, possibly for an invalid solution.

    SIGINT can arrive after verification, so interrupted=True and a status
    of "verified" can coexist. The archive retains the raw Harbor output.
    """
    metadata["harbor_trial_dir"] = None
    metadata["harbor_trial_id"] = None
    metadata["rewards"] = None
    metadata["workspace_valid"] = False
    metadata["agent"] = None
    metadata["model"] = None
    metadata["cost_usd"] = None
    paths = list((jobs / "trial").glob("*/result.json"))
    if not paths:
        metadata.setdefault("status", "interrupted" if metadata.get("interrupted") else "missing_result")
        return
    if len(paths) != 1:
        raise ValueError(f"Expected one Harbor trial under {jobs}")
    path = paths[0]
    metadata["harbor_trial_dir"] = str(path.parent.relative_to(jobs.parent))
    try:
        result = TrialResult.model_validate_json(path.read_text())
    except ValueError:
        metadata["status"] = "invalid_result"
        return

    rewards: dict[str, float] | None = None
    if result.finished_at and result.reward_valid and result.verifier_result:
        # Nonfinite metrics cannot be written to the portable JSON index.
        # The original verifier output stays in the raw trial directory.
        rewards = {
            key: value for key, value in result.verifier_result.rewards.items()
            if math.isfinite(value)
        }
    model = result.agent_info.model_info
    cost = result.compute_token_cost_totals()[-1]
    metadata["rewards"] = rewards
    metadata["status"] = "verified" if rewards is not None else "unverified"
    metadata["harbor_trial_id"] = str(result.id)
    metadata["agent"] = result.agent_info.name
    metadata["model"] = model.name if model else None
    metadata["cost_usd"] = cost if cost is not None and math.isfinite(cost) else None


def execute(root: Path, metadata: TrialMetadata) -> None:
    """Run one Harbor job and update the caller's metadata dict in place.

    The driver supplies the Adrevo trial ID, task kind, job
    template, worker slot and provenance. Those fields survive unchanged.
    This function returns None and adds the following fields.

    Process and outcome:
        elapsed_sec: Wall-clock seconds spent running Harbor, including teardown.
        exit_code: Subprocess return code, or None if unavailable.
        interrupted: Whether the worker requested SIGINT during execution.
        status: Outcome from read_result, or "worker_error" on an exception.
        error: Exception message, present only for "worker_error".

    Harbor result (None when unavailable):
        harbor_trial_dir: Trial path relative to the trial tarball root, e.g. "jobs/trial/abc".
        harbor_trial_id: Harbor's trial UUID, distinct from Adrevo's metadata["id"].
        agent: Agent harness name reported by Harbor.
        model: Model name reported by Harbor.
        cost_usd: Finite token cost reported by Harbor, in US dollars.
        rewards: Dict of finite verifier metrics, or None without verification.

    Artifact and score checks:
        workspace_valid: Whether artifacts/app under harbor_trial_dir is a real
            directory containing at least one regular, non-symlink file.
        score: Always None on return. Only run_optimization fills it later.

    For example, a verified circle packing trial might have rewards
    {"valid": 1, "reward": 2.51}. With a collected workspace,
    run_optimization then sets score to 2.51. A verified trial with valid=0
    keeps score=None. Planning and distillation check rewards["reward"]
    and read their output files separately. They never set a score.

    If execution fails early, some fields may be absent. The exception
    handler records status="worker_error", error and rewards=None.
    """
    _execute(root, metadata, stop=None)


def execute_race_trial(root: Path, metadata: TrialMetadata, stop) -> None:
    """Run an optimizer until completion or race cancellation.

    Uses the same metadata fields as execute(). On cancellation, give Harbor
    time to tear down and check for a result that finished before SIGINT.
    """
    _execute(root, metadata, stop)


def _execute(root: Path, metadata: TrialMetadata, stop) -> None:
    """Share result parsing and error reporting across both execution paths."""
    metadata["score"] = None
    try:
        _run_harbor(root / "job.yaml", metadata, stop)
        read_result(root / "jobs", metadata)
        if directory := metadata.get("harbor_trial_dir"):
            app = root / directory / "artifacts" / "app"
            metadata["workspace_valid"] = (
                app.is_dir() and app.resolve() == app
                and any(p.is_file() and not p.is_symlink() for p in app.rglob("*"))
            )
    except Exception as exc:
        metadata["status"] = "worker_error"
        metadata["error"] = str(exc)
        metadata["rewards"] = None


def cancel_and_collect(trials: list) -> Iterator[tuple[bytes, TrialMetadata]]:
    """Stop outstanding workers and recover finished peers during exceptional shutdown."""
    for _, metadata_ref in trials:
        with suppress(ray.exceptions.RayError):
            ray.cancel(metadata_ref, force=False)

    # Wait for each worker's cleanup. A cancelled task has no return value.
    for data_ref, metadata_ref in trials:
        with suppress(ray.exceptions.RayError):
            yield ray.get(data_ref), ray.get(metadata_ref)


def collect_trials(trials: list) -> Iterator[tuple[bytes, TrialMetadata]]:
    """Stream submitted trials in worker order. Report failures after saving peers."""
    errors = []
    for index, (data_ref, metadata_ref) in enumerate(trials):
        try:
            metadata = ray.get(metadata_ref)
            data = ray.get(data_ref)
        except KeyboardInterrupt:
            yield from cancel_and_collect(trials[index:])
            raise
        except ray.exceptions.RayError as exc:
            errors.append(exc)
            continue

        yield data, metadata
        if metadata.get("status") == "worker_error":
            errors.append(RuntimeError(f"{metadata['id']}: {metadata.get('error')}"))

    if errors:
        raise errors[0]
