"""Launch one Harbor subprocess and translate its native result into archive metadata."""

import math
import signal
import subprocess
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from time import monotonic, sleep

import ray
import yaml
from harbor.models.trial.result import TrialResult

from adrevo.archive import Archive
from adrevo.experiment import read_text


def write_dockerfile(root: Path, image: str) -> None:
    """Install the builder's input tree and create an empty answer directory."""
    env = root / "environment"
    (env / "Dockerfile").write_text(f"""FROM {image}
WORKDIR /app
COPY input/ /app/input/
RUN mkdir -p /app/output
""")


def write_instruction(root: Path, prompt: str, *, output: str) -> None:
    """Tell the agent where to read inputs and write its answer."""
    (root / "instruction.md").write_text(prompt.strip() + f"""

Input paths are relative to /app/input. Treat them as read-only data. Do not
implement the optimization or run the evaluator. Write your answer to
/app/output/{output}. The verifier checks that this file exists and is nonempty.
""")


def write_task_config(root: Path, timeout_sec: float) -> None:
    """Budget the agent separately from the short file check."""
    (root / "task.toml").write_text(f"""schema_version = "1.4"
[agent]
timeout_sec = {float(timeout_sec)}
[verifier]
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


def read_verified_file(data: bytes, metadata: dict, output: str) -> str:
    """Read a verified answer from the archived Harbor artifacts."""
    rewards = metadata.get("rewards") or {}
    if rewards.get("reward") != 1:
        raise RuntimeError(f"{metadata['id']} failed to produce {output}")
    path = f"{metadata['directory']}/artifacts/app/output/{output}"
    text = read_text(data, path)
    if not text.strip():
        raise ValueError(f"Empty {output} in {metadata['id']}")
    return text


def write_job(
    root: Path, settings: dict, *, timeout_sec: float | None = None,
    artifacts: list[str] | None = None,
) -> None:
    """Bind a Harbor job template to the worker's temporary task and output.

    settings is the parsed job YAML. agents[0] selects the agent and model,
    artifacts lists outputs to collect, and verifier holds job overrides.
    We set tasks and jobs_dir here once the worker knows its local paths.
    """
    if timeout_sec is not None:
        # A reused benchmark template may override the task's agent budget
        # or verifier. Let the generated task control both.
        settings["agents"][0]["override_timeout_sec"] = float(timeout_sec)
        settings["agents"][0].pop("max_timeout_sec", None)
        settings["agent_timeout_multiplier"] = 1.0
        settings["verifier"] = {}
        settings["verifier_timeout_multiplier"] = 1.0
    if artifacts is not None:
        settings["artifacts"] = artifacts
    settings.update(
        tasks=[{"path": str(root)}], datasets=[], job_name="trial",
        jobs_dir=str(root / "jobs"), n_samples=1, retry={"max_retries": 0},
    )
    (root / "job.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))


@ray.remote(num_cpus=0)
class Cancellation:
    """One signal per batch, reachable even when workers occupy all Ray CPUs."""

    def __init__(self):
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def is_set(self) -> bool:
        return self.cancelled


def run_harbor(job_yaml: Path, stop, metadata: dict) -> None:
    """Record the Harbor process lifetime, including teardown after cancellation.

    A pre-launch cancellation sets status to "cancelled_before_start" and
    leaves elapsed_sec at 0, exit_code at None and interrupted at False.
    Otherwise read_result determines status from the trial's result.json.
    """
    metadata.update(elapsed_sec=0.0, interrupted=False, exit_code=None)
    if ray.get(stop.is_set.remote()):
        metadata.update(status="cancelled_before_start")
        return
    started = monotonic()
    interrupted = False
    process = subprocess.Popen(
        ["harbor", "run", "-c", str(job_yaml)],
        cwd=job_yaml.parent,
        start_new_session=True,
    )
    try:
        while process.poll() is None and not ray.get(stop.is_set.remote()):
            sleep(0.2)
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.send_signal(signal.SIGINT)
                interrupted = True
        process.wait()
    metadata.update(
        elapsed_sec=monotonic() - started, exit_code=process.returncode, interrupted=interrupted,
    )


def read_result(jobs: Path, metadata: dict) -> None:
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
    metadata.update(directory=None, rewards=None, workspace_valid=False,
                    trial_id=None, agent=None, model=None, cost_usd=None)
    paths = list((jobs / "trial").glob("*/result.json"))
    if not paths:
        metadata.setdefault("status", "interrupted" if metadata["interrupted"] else "missing_result")
        return
    if len(paths) != 1:
        raise ValueError(f"Expected one Harbor trial under {jobs}")
    path = paths[0]
    metadata["directory"] = str(path.parent.relative_to(jobs.parent))
    try:
        result = TrialResult.model_validate_json(path.read_text())
    except ValueError:
        metadata["status"] = "invalid_result"
        return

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
    metadata.update(
        rewards=rewards,
        status="verified" if rewards is not None else "unverified",
        trial_id=str(result.id),
        agent=result.agent_info.name,
        model=model.name if model else None,
        cost_usd=cost if cost is not None and math.isfinite(cost) else None,
    )


def execute(root: Path, stop, metadata: dict) -> None:
    """Run one Harbor job and update the caller's metadata dict in place.

    Archive.metadata supplies the Adrevo experiment id, task kind, job
    template, worker slot and provenance. Those fields survive unchanged.
    This function returns None and adds the following fields.

    Process and outcome:
        elapsed_sec: Wall-clock seconds spent running Harbor, including teardown.
        exit_code: Subprocess return code, or None if unavailable.
        interrupted: Whether the worker requested SIGINT during execution.
        status: Outcome from read_result, or "worker_error" on an exception.
        error: Exception message, present only for "worker_error".

    Harbor result (None when unavailable):
        directory: Trial path relative to the experiment tarball root, e.g. "jobs/trial/abc".
        trial_id: Harbor's trial UUID, distinct from Adrevo's metadata["id"].
        agent: Agent harness name reported by Harbor.
        model: Model name reported by Harbor.
        cost_usd: Finite token cost reported by Harbor, in US dollars.
        rewards: Dict of finite verifier metrics, or None without verification.

    Artifact and score checks:
        workspace_valid: Whether artifacts/app under directory is a real
            directory containing at least one regular, non-symlink file.
        score: Always None on return. Only run_optimization fills it later.

    For example, a verified circle packing trial might have rewards
    {"valid": 1, "combined_score": 2.51}. With a collected workspace,
    run_optimization then sets score to 2.51. A verified trial with valid=0
    keeps score=None. Planning and distillation check rewards["reward"]
    and read their output files separately. They never set a score.

    If execution fails early, some fields may be absent. The exception
    handler records status="worker_error", error and rewards=None.
    """
    metadata["score"] = None
    try:
        run_harbor(root / "job.yaml", stop, metadata)
        read_result(root / "jobs", metadata)
        if directory := metadata["directory"]:
            app = root / directory / "artifacts" / "app"
            metadata["workspace_valid"] = (
                app.is_dir() and app.resolve() == app
                and any(p.is_file() and not p.is_symlink() for p in app.rglob("*"))
            )
    except Exception as exc:
        metadata.update(status="worker_error", error=str(exc), rewards=None)


def save_return(pending: dict, ref, metadata: dict, archive: Archive) -> None:
    """Fetch the binary return only after the driver inspected its metadata.

    pending maps the metadata ObjectRef to the tarball ObjectRef from the
    same invocation. ref is the key and metadata is its resolved value.
    Removing the pair after saving releases the batch's reference to the bytes.
    """
    archive.save(ray.get(pending[ref]), metadata)
    del pending[ref]


def finish(pending: dict, completed: list[dict], stop, archive: Archive) -> None:
    """Cancel unfinished work, collect late results and index in submission order.

    completed holds metadata dictionaries for trials already saved to disk.
    pending includes any trial whose bytes still need saving, even the trial
    that triggered first_win. Both loops call this in finally so a failure
    in one slot still lets the driver save the other workers' results.
    """
    errors = []
    if pending:
        try:
            ray.get(stop.cancel.remote())
        except ray.exceptions.RayError as exc:
            errors.append(exc)
    while pending:
        ref = next(iter(pending))
        try:
            metadata = ray.get(ref)
            save_return(pending, ref, metadata, archive)
            completed.append(metadata)
        except (ray.exceptions.RayError, OSError) as exc:
            pending.pop(ref, None)
            errors.append(exc)
    archive.index(completed)
    for record in completed:
        if record["status"] == "worker_error":
            errors.append(RuntimeError(f"{record['id']}: {record['error']}"))
    if errors:
        raise errors[0]


def collect(archive: Archive, stop, submissions: Iterable) -> list[dict]:
    """Archive a batch of (tarball ref, metadata ref) pairs in worker order.

    Consume submissions inside the try block so even a partial batch gets
    cancelled and drained if launching another worker fails.
    """
    pending = {}
    completed = []
    try:
        for data_ref, meta_ref in submissions:
            pending[meta_ref] = data_ref
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            ref = ready[0]
            metadata = ray.get(ref)
            save_return(pending, ref, metadata, archive)
            completed.append(metadata)
    finally:
        # finish indexes and sorts completed records by worker ID.
        finish(pending, completed, stop, archive)
    return completed
