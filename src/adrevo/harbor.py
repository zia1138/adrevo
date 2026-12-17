"""Launch one Harbor subprocess and translate its native result into archive metadata."""

import math
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from time import monotonic, sleep

import ray
import yaml
from harbor.models.trial.result import TrialResult

from adrevo.archive import Archive


def write_job(root: Path, settings: dict) -> None:
    """Bind one template to the worker's temporary task and output paths."""
    settings.update(
        tasks=[{"path": str(root / "task")}], datasets=[], job_name="trial",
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
    """Cooperate with cancellation so Harbor can finish teardown before packaging."""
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
    """Record only finished verifier rewards, even if Harbor received SIGINT.

    The directory is relative to the tarball root. Preserve the raw result
    in jobs/ even when it cannot be parsed or contains nonfinite scores.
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
    """Keep partial outputs available for packaging when Harbor fails or is stopped."""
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
    """Fetch the binary return only after the driver inspected its metadata."""
    archive.save(ray.get(pending[ref]), metadata)
    del pending[ref]


def finish(pending: dict, completed: list[dict], stop, archive: Archive) -> None:
    """Cancel unfinished work, collect late results and index in submission order.

    Both worker types call this on the driver in finally. A Ray failure in
    one slot must not discard the other workers' archives.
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
