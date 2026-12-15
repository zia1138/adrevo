"""Run the Harbor side of the search on Ray workers.

Start at run_worker for the outer loop over parents. Within one parent claim,
_run_claim tries jobs in order. Each call to run_trial starts a fresh copy
of the parent task and lets Harbor handle the agent loop and verification.
ProgramDatabase decides when to stop, escalate or change parents.
"""

import json
import math
import os
import signal
import subprocess
import time
import tomllib
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import ray
from harbor.cli.config_sources import load_config_source

from adrevo.config import AdrevoConfig
from adrevo.database import Claim, Trial
from adrevo.utils import unpack_task, zip_task, zip_trial


def artifact_paths(task: Path) -> dict[Path, Path]:
    """Map each declared artifact to the file it replaces in the next task.

    For example, Harbor saves /app/main.py as artifacts/app/main.py. The
    mapping pairs app/main.py with <task>/environment/main.py. An explicit
    destination changes where we read the artifact. Its source still determines
    which file goes into the next environment.
    """
    config = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
    artifacts = config.get("artifacts", [])
    if not artifacts:
        raise ValueError("Declare the files to evolve in task.toml artifacts.")

    paths = {}
    for entry in artifacts:
        if isinstance(entry, str):
            entry = {"source": entry}
        source = Path(entry["source"])
        relative = source.relative_to("/app")
        destination = Path(entry.get("destination") or source.relative_to("/"))
        if ".." in relative.parts or ".." in destination.parts or destination.is_absolute():
            raise ValueError(f"Unsafe artifact path: {entry}")

        target = task / "environment" / relative
        if not target.is_file() or relative == Path("Dockerfile"):
            raise ValueError(f"Expected an existing evolvable file: {relative}")
        paths[destination] = target
    return paths


def _run_harbor(
    command: list[str], task: Path, db, claim: Claim, config: AdrevoConfig
) -> bool:
    """Wait for Harbor while checking whether the parent is still current.

    Return True on a clean exit and False on preemption. A nonzero exit
    raises CalledProcessError so run_trial can record the failure. Always
    stop a running process before its temporary task directory disappears.
    """
    # Another worker may have advanced the search while we unpacked the ZIP.
    if ray.get(db.should_preempt_claim.remote(claim.claim_id)):
        return False
    # A separate session lets us stop this job's process group independently.
    process = subprocess.Popen(command, cwd=task, start_new_session=True)
    try:
        while True:
            try:
                code = process.wait(timeout=config.preempt_poll_sec)
            except subprocess.TimeoutExpired:
                if ray.get(db.should_preempt_claim.remote(claim.claim_id)):
                    return False
                continue
            if code:
                raise subprocess.CalledProcessError(code, command)
            return True
    finally:
        if process.poll() is None:
            # Give Harbor a chance to tear down its environment before killing
            # the whole group, including any remaining subprocesses.
            process.terminate()
            try:
                process.wait(timeout=config.evaluator_termination_grace_sec)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def _prepare_job(
    task: Path, job_path: Path, claim: Claim, trial: Trial, config: AdrevoConfig
) -> None:
    """Select the leased rank and append claim-specific instructions for this run.

    The parent ZIP keeps all original job files and original instructions. The
    working job lives beside the task so hints never accumulate in descendants.
    """
    job = load_config_source(task / trial.job_file)
    if claim.parent_id is None:
        # Run the original submission through the same verifier as its children.
        job["agents"] = [{"name": "nop"}]
    else:
        # After a backtrack the immediate parent can have a weaker score than
        # the global winner. This is the target the database will actually use.
        direction = "higher" if config.maximize_combined_score else "lower"
        hint = (
            f"The parent has a verified score of {claim.parent_score}. "
            f"A strictly {direction} score is an improvement."
        )
        if claim.strategy:
            hint += f"\nSuggested strategy: {claim.strategy}"
        job.setdefault("extra_instructions", []).append(hint)
        if config.record_workspace:
            # Harbor records observed edits for review. Only the final
            # verified files can become a parent in a later generation.
            job.setdefault("environment", {})["record"] = True
    job_path.write_text(json.dumps(job), encoding="utf-8")


def _collect_result(
    task: Path,
    job_dir: Path,
    trial: Trial,
    replacements: dict[Path, Path],
    config: AdrevoConfig,
) -> bytes:
    """Build a child ZIP from one verified trial in the worker's private copy.

    Harbor writes an aggregate result at the job root and a result in each
    trial directory. Read the latter so the reward and artifacts come from
    the same invocation. Preserve the parent's verifier and instructions.
    """
    results = list(job_dir.glob("*/result.json"))
    if len(results) != 1:
        raise ValueError(f"Expected one Harbor trial, found {len(results)}")
    result_path = results[0]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    trial.harbor_id = result["id"]
    trial.harbor_name = result["trial_name"]
    # Keep the YAML identity for startup failures. Once Harbor reports the
    # actual agent and model, use those values for the trial and its child.
    info = result.get("agent_info") or {}
    trial.agent = info.get("name") or trial.agent
    model = info.get("model_info") or {}
    if model.get("name"):
        provider = model.get("provider")
        trial.model_id = f"{provider}/{model['name']}" if provider else model["name"]

    if not result["reward_valid"]:
        error = result.get("exception_info") or {}
        raise ValueError(error.get("exception_message", "Harbor returned no valid reward"))

    score = result["verifier_result"]["rewards"]["reward"]
    if type(score) not in (float, int) or not math.isfinite(score):
        raise ValueError(f"Invalid Harbor reward: {score}")

    for destination, target in replacements.items():
        artifact = result_path.parent / "artifacts" / destination
        # Resolving the full path also catches links in intermediate directories.
        if not artifact.is_file() or artifact.resolve() != artifact:
            raise ValueError(f"Missing or linked Harbor artifact: {destination}")
        target.write_bytes(artifact.read_bytes())
    # Publish a score only once the worker can also return the complete task.
    child_zip = zip_task(task, config.job_ladder)
    trial.score = float(score)
    return child_zip


def run_trial(
    parent_zip: bytes, db, claim: Claim, trial: Trial, config: AdrevoConfig
) -> str:
    """Run one leased job and return the database's decision for this claim.

    The temporary directory holds three independent pieces. task/ starts as
    the parent and becomes the candidate, job.json holds the selected job and hints, and
    jobs/trial/ contains Harbor's output. The worker sends the candidate and
    job archives back through Ray before deleting the local files.
    """
    with TemporaryDirectory() as directory:
        work = Path(directory).resolve()
        task = work / "task"
        job_path = work / "job.json"
        jobs = work / "jobs"
        command = ["harbor", "run", "--config", str(job_path), "--path", str(task)]
        command.extend(["--jobs-dir", str(jobs), "--job-name", "trial"])
        # Evolved source files are part of the image build context. Rebuild
        # from this parent and request one result for this job lease.
        command.extend(["--n-samples", "1", "--force-build"])

        child_zip = None
        started = time.monotonic()
        try:
            unpack_task(parent_zip, task)
            replacements = artifact_paths(task)
            _prepare_job(task, job_path, claim, trial, config)
            if _run_harbor(command, task, db, claim, config):
                child_zip = _collect_result(
                    task, jobs / "trial", trial, replacements, config
                )
        except (subprocess.CalledProcessError, ValueError, KeyError, TypeError, OSError) as exc:
            # Keep the trial for diagnosis. A missing reward or failed command
            # must not trigger a backtrack as if it were a verified regression.
            trial.error = str(exc)
            print(f"Harbor trial {trial.id} failed: {exc}", flush=True)
        trial.runtime_sec = time.monotonic() - started
        # A failed or preempted run can still have useful logs and file history.
        provenance = zip_trial(jobs / "trial")
        return ray.get(db.complete_trial.remote(trial, child_zip, provenance))


def _run_claim(
    db, claim: Claim, parent_zip: bytes, config: AdrevoConfig, verbose: bool
) -> str:
    """Keep the parent and strategy fixed while trying successive jobs.

    The worker holds a copy of the claim. The database owns its live state
    and chooses the next rank each time the worker requests a lease. When
    it returns "escalate", reuse parent_zip so each job gets the same input.
    """
    outcome = "error"
    try:
        while True:
            trial = ray.get(db.acquire_job.remote(claim.claim_id))
            if trial is None:
                # A worker can become stale while queued, before Harbor starts.
                if ray.get(db.should_preempt_claim.remote(claim.claim_id)):
                    outcome = "stale"
                    return outcome
                time.sleep(config.preempt_poll_sec)
                continue

            label = f"Worker {claim.worker_id}, generation {claim.generation}"
            if verbose:
                print(
                    f"{label}: {trial.job_file} ({trial.model_id}) on {claim.parent_id} "
                    f"(epoch {claim.search_epoch})",
                    flush=True,
                )
            decision = run_trial(parent_zip, db, claim, trial, config)
            if verbose or trial.score is not None:
                print(
                    f"{label}: {trial.job_file} ({trial.model_id}) "
                    f"scored {trial.score}, {decision}",
                    flush=True,
                )
            if decision != "escalate":
                outcome = decision
                return outcome
    finally:
        # Covers a worker interrupted in the queue or before complete_trial.
        ray.get(db.finish_claim.remote(claim.claim_id, outcome))


@ray.remote(num_cpus=1, max_retries=0)
def score_seed(db, config: AdrevoConfig, task_zip: bytes) -> None:
    """Verify generation zero once before allowing any improvement claims."""
    claim = ray.get(db.claim_seed.remote())
    outcome = _run_claim(db, claim, task_zip, config, verbose=False)
    if outcome == "error":
        raise RuntimeError("Harbor could not score the initial task with nop.")


@ray.remote(num_cpus=1, max_retries=0)
def run_worker(worker_id: int, db, config: AdrevoConfig, verbose: bool) -> None:
    """Keep claiming the current search focus until shutdown or budget exhaustion."""
    while True:
        # Fetch the parent anew even after a win. Another worker may already
        # have advanced the branch or caused a backtrack.
        work = ray.get(db.claim_next_parent.remote(worker_id))
        if work is None:
            return
        claim, parent_zip = work
        _run_claim(db, claim, parent_zip, config, verbose)
