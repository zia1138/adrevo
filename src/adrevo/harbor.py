"""Run one Harbor job per temporary task directory on a Ray worker.

Before execution, a role builder copies the snapshot into an empty root,
stages any history, and writes the prompt and selected job configuration.
Harbor runs with this root as its working directory.

    root/
        task.toml
        environment/
            Dockerfile
            app/                  starting files installed at /app
        tests/test.sh             benchmark or output verifier
        solution/                 optional reference solution
        instruction.md            request for this job
        job.yaml                  points to the task at ./

Harbor leaves those inputs in place. A completed run adds its own output
under the same root. Harbor chooses both directory names.

    root/jobs/<job>/<trial>/
        result.json               trial result and verifier rewards
        agent/                    agent logs and trajectory when available
        verifier/                 verifier output
        artifacts/app/            files collected from the container's /app

package_job() adds root/adrevo_metadata.json and packs the entire root
before cleanup. The driver saves those bytes as jobs/<adrevo-id>.tar.gz.
The outer filename identifies the Adrevo job. The inner jobs/ tree belongs
to Harbor and may be incomplete or absent after cancellation.
"""

import math
import os
import shutil
import subprocess
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import yaml
from harbor.constants import MAIN_SERVICE_NAME
from harbor.models.job.config import JobConfig
from harbor.models.task import artifacts as harbor_artifacts
from harbor.models.task.config import TaskConfig
from harbor.models.trial.result import TrialResult
from loguru import logger

from adrevo import files, parallel
from adrevo.archive import INSTRUCTION_PATHS
from adrevo.records import JobMetadata


def validate_task(root: Path) -> None:
    """Check the benchmark layout, task schema and /app artifact mapping."""
    if not (root / "environment/app").is_dir():
        raise ValueError("Place the initial application in environment/app/")
    # Each task builder supplies its own instruction.md.
    for name in ("task.toml", "environment/Dockerfile", "tests/test.sh"):
        if not (root / name).is_file():
            raise ValueError(f"Missing base task file {root / name}")

    app = root / "environment/app"
    for name in INSTRUCTION_PATHS:
        instruction = app / name
        if instruction.is_symlink() or not instruction.is_file() or not instruction.read_text().strip():
            raise ValueError(f"Provide a nonempty instruction file at {instruction}")

    # Optimizers can create the first knowledge file during the search.
    knowledge = app / "KNOWLEDGE.md"
    if knowledge.is_symlink() or (knowledge.exists() and not knowledge.is_file()):
        raise ValueError(f"Expected an optional regular file at {knowledge}")

    # Promotion requires Harbor to collect the /app application.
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


def validate_job(job_yaml_path: Path) -> None:
    """All roles run the supplied job verbatim from the extracted task root."""
    job_yaml = job_yaml_path.read_bytes()
    job = JobConfig.model_validate(_parse_job_yaml(job_yaml, str(job_yaml_path)))
    if job.verifier.disable or job.install_only or job.source_jobs:
        raise ValueError(f"{job_yaml_path} must run an agent and verifier in a new trial")

    # Both the worker and anyone replaying the archive run from the task root.
    if job.datasets or len(job.tasks) != 1 or job.tasks[0].path != Path(".") or job.tasks[0].git_url:
        raise ValueError(f"{job_yaml_path} must specify one local task at ./ and no datasets")
    if job.n_samples != 1 or job.retry.max_retries != 0:
        raise ValueError(f"{job_yaml_path} must use one sample and zero retries")
    if job.jobs_dir != Path("jobs") or "job_name" in job.model_fields_set:
        raise ValueError(f"{job_yaml_path} must use jobs/ and omit job_name for fresh replays")


def install_output_verifier(root: Path) -> None:
    """Only planners and distillers replace the benchmark verifier in their private task."""
    verifier = root / "tests/test.sh"
    shutil.copyfile(Path(__file__).with_name("output_verifier.sh"), verifier)
    verifier.chmod(0o755)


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


def _parse_job_yaml(job_yaml: bytes, source: str = "Job YAML") -> dict:
    """Read a Harbor v2 job with exactly one agent from the project."""
    job = yaml.safe_load(job_yaml)
    if not isinstance(job, dict) or job.get("schema_version") != 2:
        raise ValueError(f"{source} must be a Harbor v2 job")
    agents = job.get("agents")
    if not isinstance(agents, list) or len(agents) != 1 or not isinstance(agents[0], dict):
        raise ValueError(f"{source} must define exactly one agent")
    if not (agents[0].get("name") or agents[0].get("import_path")):
        raise ValueError(f"{source} needs an agent name or import_path")
    return job


def describe_agent(job_yaml: bytes) -> dict[str, str | None]:
    """Expose only the harness and model to the portfolio planner."""
    agent = _parse_job_yaml(job_yaml)["agents"][0]
    return {
        "harness": agent.get("name") or agent.get("import_path"),
        "model": agent.get("model_name"),
    }


def package_job(root: Path, metadata: JobMetadata) -> bytes:
    """Keep both environment/app/ and any collected artifacts/app/ for replay.

    execute() updates metadata in memory. This is
    where the worker first writes that record to root/adrevo_metadata.json,
    after the optimizer has had a chance to assign a score.

    The metadata paths are relative to root, so they still locate the same
    files after the archived job is unpacked in a different directory.
    """
    logger.info("{} | packaging job | status {}", metadata["id"], metadata.get("status"))
    files.write_json(root / files.JOB_METADATA, metadata)
    return files.pack(root)


def _run_harbor(root: Path, metadata: JobMetadata, stop_signal) -> None:
    """Run Harbor and record its lifetime, including teardown after cancellation.

    Check the driver's stop signal before launch and while Harbor runs.
    Return normally after teardown so the worker can archive partial output.

    A pre-launch cancellation sets status to "cancelled_before_start" and
    leaves elapsed_sec at 0, exit_code at None and interrupted at False.
    Otherwise read_result determines status from the trial's result.json.
    """
    metadata["elapsed_sec"] = 0.0
    metadata["interrupted"] = False
    metadata["exit_code"] = None
    if parallel.stop_requested(stop_signal):
        metadata["status"] = "cancelled_before_start"
        logger.info("{} | cancelled before Harbor launch", metadata["id"])
        return

    # job.yaml resolves ./ here. Harbor writes its results beneath root/jobs/.
    started = monotonic()
    process = subprocess.Popen(
        ["harbor", "run", "-c", "job.yaml"],
        cwd=root,
        start_new_session=True,
    )
    try:
        logger.info("{} | started Harbor PID {} in {}", metadata["id"], process.pid, root)
        while process.poll() is None:
            if parallel.stop_requested(stop_signal):
                break
            sleep(0.5)
    finally:
        # Ray can leave SIGINT blocked in child processes. On POSIX, terminate()
        # sends SIGTERM, which Harbor handles as a request for graceful shutdown.
        if process.poll() is None:
            with suppress(ProcessLookupError):
                logger.info(
                    "{} | waiting 3 seconds before sending SIGTERM to Harbor PID {}",
                    metadata["id"], process.pid,
                )
                sleep(3)
                process.terminate()
                metadata["interrupted"] = True
                logger.info(
                    "{} | sent SIGTERM to Harbor PID {} | waiting for teardown",
                    metadata["id"], process.pid,
                )
        # Keep the job directory alive until Harbor finishes teardown.
        metadata["exit_code"] = process.wait()
        metadata["elapsed_sec"] = monotonic() - started
        logger.info(
            "{} | Harbor PID {} exited with code {} after {:.1f}s",
            metadata["id"], process.pid, metadata["exit_code"], metadata["elapsed_sec"],
        )


def read_result(jobs: Path, metadata: JobMetadata) -> None:
    """Read one trial result from root/jobs/ and update metadata in place.

    For a result at root/jobs/J/T/result.json, the path supplies:

        harbor_job_dir    jobs/J
        harbor_trial_dir  jobs/J/T
        trial_artifacts   jobs/J/T/artifacts   (if the directory exists)

    J and T are Harbor directory names. The trial UUID (harbor_trial_id)
    comes from the JSON field id. The driver's metadata["id"] stays unchanged.
    All paths are relative to root so they survive packaging and replay.

    With no matching result the paths remain None, even if a partial jobs/
    tree exists. Multiple matches raise an error. A malformed result can
    still supply paths because we record them before parsing the JSON.

    Possible values of metadata["status"] after this step:
        cancelled_before_start: The worker skipped launching Harbor.
        interrupted: The worker requested interruption and found no result.
        missing_result: No result appeared after a normal launch.
        invalid_result: Harbor's TrialResult could not parse the result.
        unverified: The result parsed but lacked a finished, valid verifier result.
        verified: The verifier reported rewards, possibly for an invalid solution.

    SIGTERM can arrive after verification, so interrupted=True and a status
    of "verified" can coexist. The archive retains the raw Harbor output.
    """
    metadata["trial_artifacts"] = None
    metadata["harbor_job_dir"] = None
    metadata["harbor_trial_dir"] = None
    metadata["harbor_trial_id"] = None
    metadata["rewards"] = None
    metadata["app_artifacts_valid"] = False
    metadata["agent"] = None
    metadata["model"] = None
    metadata["cost_usd"] = None
    # Start at root/jobs/. Match <job>/<trial>/result.json one level below
    # Harbor's job summary at <job>/result.json.
    paths = list(jobs.glob("*/*/result.json"))
    if not paths:
        metadata.setdefault("status", "interrupted" if metadata.get("interrupted") else "missing_result")
        return
    if len(paths) != 1:
        raise ValueError(f"Expected one Harbor trial under {jobs}")
    path = paths[0]
    # Strip the temporary root but keep jobs/ so archived paths work unchanged.
    trial_dir = path.parent.relative_to(jobs.parent)
    metadata["harbor_job_dir"] = str(trial_dir.parent)
    metadata["harbor_trial_dir"] = str(trial_dir)
    if (path.parent / "artifacts").is_dir():
        metadata["trial_artifacts"] = str(trial_dir / "artifacts")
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
    # A trial can include several step errors. Respect an explicit no-retry
    # policy on any of them, and never repeat a verified experiment.
    errors = result.recorded_exceptions()
    metadata["retryable_error"] = (
        rewards is None and bool(errors) and all(exc.policy.should_retry for exc in errors)
    )
    # The trial directory name is only a path component. Use Harbor's
    # reported UUID to identify this execution independently of its location.
    metadata["harbor_trial_id"] = str(result.id)
    metadata["agent"] = result.agent_info.name
    metadata["model"] = model.name if model else None
    metadata["cost_usd"] = cost if cost is not None and math.isfinite(cost) else None


def execute(root: Path, metadata: JobMetadata, stop_signal) -> None:
    """Run a planner, optimizer or distiller job. Return None and change two things:

    1. On disk, Harbor runs from the prepared task root and creates jobs/.
       The input environment/app/ stays in place. A completed run adds:

           root/jobs/<job>/<trial>/result.json
           root/jobs/<job>/<trial>/artifacts/app/

    2. In memory, update the caller's metadata dict with process details,
       the relative paths above, the trial UUID and verifier results.
       read_result() derives paths from the location of result.json and
       reads the UUID from its contents. Early failures may leave no files.

    The driver supplies the Adrevo job ID, task kind, job
    YAML filename, worker slot and provenance. Those fields survive unchanged.
    The caller then uses package_job() to persist the record and files.

    Process and outcome:
        elapsed_sec: Wall-clock seconds spent running Harbor, including teardown.
        exit_code: Subprocess return code, or None if unavailable.
        interrupted: Whether the worker requested SIGTERM during execution.
        status: Outcome from read_result, or "worker_error" on an exception.
        retryable_error: Whether Harbor allows retrying all recorded errors on an unverified trial.
        error: Exception message, present only for "worker_error".

    Harbor result (None when unavailable):
        harbor_job_dir: Harbor job directory relative to the worker's task root.
        trial_artifacts: Collected output directory relative to the same root.
        harbor_trial_dir: Trial path relative to the job archive root, "jobs/<job>/<trial>".
        harbor_trial_id: Harbor's trial UUID, distinct from Adrevo's metadata["id"].
        agent: Agent harness name reported by Harbor.
        model: Model name reported by Harbor.
        cost_usd: Finite token cost reported by Harbor, in US dollars.
        rewards: Dict of finite verifier metrics, or None without verification.

    Artifact and score checks:
        app_artifacts_valid: Whether artifacts/app under harbor_trial_dir is a real
            directory containing at least one regular, non-symlink file.
        score: Always None on return. Only run_optimizer fills it later.

    For example, a verified circle packing trial might have rewards
    {"valid": 1, "reward": 2.51}. With a collected application,
    run_optimizer then sets score to 2.51. A verified trial with valid=0
    keeps score=None. Planning and distillation check rewards["reward"]
    and read their output files separately. They never set a score.

    If execution fails early, some fields may be absent. The exception
    handler records status="worker_error", error and rewards=None.

    A stop before launch leaves no jobs/ tree. During execution we send
    SIGTERM, wait for teardown and inspect any result Harbor wrote. An
    interrupted job can still have verified rewards and usable artifacts.
    """
    metadata["score"] = None
    try:
        # Harbor owns root/jobs/. The subprocess wrapper records timing,
        # exit code and interruption on the worker's copy of the driver record.
        _run_harbor(root, metadata, stop_signal)
        # Read the files Harbor left behind, even after a nonzero exit.
        # This fills in paths, trial identity, verification status and rewards.
        read_result(root / "jobs", metadata)
        if metadata.get("trial_artifacts"):
            # environment/app/ still holds the input, even if collection failed.
            # Check the trial's collected copy before accepting an optimizer score.
            app = root / files.trial_artifacts(metadata) / "app"
            metadata["app_artifacts_valid"] = (
                app.is_dir() and app.resolve() == app
                and any(p.is_file() and not p.is_symlink() for p in app.rglob("*"))
            )
    except Exception as exc:
        logger.error(
            "{} | Harbor execution or result processing failed ({})",
            metadata["id"], type(exc).__name__,
        )
        metadata["status"] = "worker_error"
        metadata["error"] = str(exc)
        metadata["rewards"] = None
