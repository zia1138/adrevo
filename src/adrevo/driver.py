"""Coordinate a run from the machine that owns the project and results directory.

The driver sends the seed task to Ray, waits for a verified baseline, then
starts long-lived workers. The database actor assigns work and records each
result. The driver periodically copies those results to local storage, so
workers on other machines need no access to the driver's filesystem.
"""

import json
import signal
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import ray

from adrevo.agents import run_worker, score_seed
from adrevo.config import AdrevoConfig, load_job_identities, validate_adrevo
from adrevo.database import ProgramDatabase
from adrevo.utils import zip_task


class AdrevoDriver:
    """Keep durable results local while Ray schedules work on any available node."""

    def __init__(
        self,
        evo_config: AdrevoConfig,
        project_dir: str | Path,
        results_dir: Path,
        verbose: bool = False,
    ):
        """Validate the search settings before run_ray creates any results."""
        validate_adrevo(evo_config)
        self.config = evo_config
        self.task_dir = Path(project_dir)
        self.results_dir = Path(results_dir)
        self.verbose = verbose
        self.pending: list[ray.ObjectRef] = []
        self.stop_requested = False

    def run_ray(self) -> Path:
        """Run evolution and return the local path to the global winner's ZIP.

        The seed must finish before workers can claim a parent. After that,
        workers ask the database directly for more work as they finish.
        The final checkpoint runs on normal return, interruption and failure.
        """
        identities = load_job_identities(self.task_dir, self.config.job_ladder)
        seed = zip_task(self.task_dir, self.config.job_ladder)
        self.results_dir.mkdir(parents=True, exist_ok=False)
        (self.results_dir / "trials").mkdir()
        with self._shutdown_signals(), ExitStack() as cleanup:
            self.db = ProgramDatabase.remote(self.config, identities)
            # ExitStack unwinds in reverse. Stop workers, close any claims they
            # left behind, save the final state, then destroy the database.
            cleanup.callback(ray.kill, self.db)
            cleanup.callback(self._checkpoint)
            cleanup.callback(self._close_abandoned_claims)
            cleanup.callback(self._stop_workers)

            self.pending.append(score_seed.remote(self.db, self.config, seed))
            self._wait_for_workers()
            self._checkpoint()
            baseline = ray.get(self.db.best.remote())
            if baseline is None:
                raise RuntimeError("Missing Harbor baseline.")
            print(f"Generation 0 (nop): {baseline.score}", flush=True)

            # With a zero generation budget the verified seed is the winner.
            workers = min(self.config.num_agent_workers, self.config.max_generations)
            for worker_id in range(workers):
                if self.stop_requested:
                    raise KeyboardInterrupt
                ref = run_worker.remote(worker_id, self.db, self.config, self.verbose)
                self.pending.append(ref)
            self._wait_for_workers()
            best = ray.get(self.db.best.remote())
            return self.results_dir / best.filename

    @contextmanager
    def _shutdown_signals(self):
        """Handle Ctrl-C and SIGTERM for this run, then restore prior handlers."""
        # Only set a flag in the signal handler. The driver performs Ray calls
        # from the wait loop, including when interrupted during the nop trial.
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        def request_stop(signum, frame):
            self.stop_requested = True

        previous = {
            sig: signal.signal(sig, request_stop)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            yield
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def _wait_for_workers(self) -> None:
        """Checkpoint while work runs and propagate the first failed Ray task."""
        next_checkpoint = time.monotonic() + self.config.dl_evostate_freq
        while self.pending:
            if self.stop_requested:
                raise KeyboardInterrupt
            # Each reference covers an entire worker loop. Wake periodically
            # even if every worker is still inside its first Harbor trial.
            ready, self.pending = ray.wait(self.pending, timeout=0.5)
            for ref in ready:
                ray.get(ref)  # Surface worker failures and stop the rest of the pool.
            if time.monotonic() >= next_checkpoint:
                self._checkpoint()
                next_checkpoint = time.monotonic() + self.config.dl_evostate_freq
        if self.stop_requested:
            raise KeyboardInterrupt

    def _stop_workers(self) -> None:
        """Revoke outstanding claims and allow Harbor to finish cleanup."""
        if not self.pending:
            return
        print("Stopping Harbor trials and saving completed generations.", flush=True)
        ray.get(self.db.request_cancellation.remote())
        # Allow one poll to notice cancellation, Harbor's termination grace
        # period, and five seconds to report the final result to the actor.
        timeout = (
            self.config.preempt_poll_sec + self.config.evaluator_termination_grace_sec + 5
        )
        _, remaining = ray.wait(
            self.pending, num_returns=len(self.pending), timeout=timeout
        )
        for ref in remaining:
            ray.cancel(ref, force=True)

    def _close_abandoned_claims(self) -> None:
        """The last worker can crash after ray.wait has emptied the pending list."""
        ray.get(self.db.close_abandoned_claims.remote())

    def _checkpoint(self) -> None:
        """Save one snapshot while workers continue to update the database.

        Each program has an immutable ZIP named by its ID. Trial logs live
        under trials/ and stay in the actor until acknowledged. Writing
        database_state.json last keeps the previous index usable if the
        driver is interrupted partway through downloading the archives.
        """
        state = ray.get(self.db.snapshot.remote())
        for program in state["programs"]:
            program_id = program["id"]
            archive = self.results_dir / f"{program_id}.zip"
            if not archive.exists():
                contents = ray.get(self.db.get_zip_bytes.remote(program_id))
                self._write_atomic(archive, contents)

        pending = state.pop("pending_archives")
        for trial_id in pending:
            archive = self.results_dir / state["trials"][trial_id]["archive"]
            contents = ray.get(self.db.get_trial_archive.remote(trial_id))
            self._write_atomic(archive, contents)

        self._write_atomic(
            self.results_dir / "database_state.json",
            (json.dumps(state, indent=2) + "\n").encode("utf-8"),
        )
        if pending:
            ray.get(self.db.acknowledge_archives.remote(pending))

    @staticmethod
    def _write_atomic(path: Path, data: bytes) -> None:
        """Replace a file in one rename so readers never see partial contents."""
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
