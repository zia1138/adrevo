"""Coordinate cancellation and collect Ray results in submission order.

Each worker returns two references, one for the job tarball and one for
metadata. The driver can inspect scores before fetching large artifacts.
"""

from collections.abc import Iterator

import ray
from loguru import logger

from adrevo.records import JobMetadata


@ray.remote(num_cpus=0)
class Cancellation:
    """One stop signal per planner, distiller or group of racing optimizers.

    Reserve no CPU so the driver can signal workers even when all CPUs are busy.
    """

    def __init__(self):
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def is_set(self) -> bool:
        return self.cancelled


def request_stop(stop) -> None:
    """Set the shared flag without cancelling the Ray tasks that return job archives."""
    interruptible_get(stop.cancel.remote())


def cancellation_requested(stop) -> bool:
    """Check the shared flag before launching Harbor and while it runs."""
    return ray.get(stop.is_set.remote())


def interruptible_get(ref):
    """Return to Python every 200 ms so Ctrl-C can interrupt collection or cleanup.

    A poll timeout ends only this wait. Keep waiting for the same result
    and let KeyboardInterrupt and worker failures reach the caller.
    """
    while True:
        try:
            return ray.get(ref, timeout=0.2)
        except ray.exceptions.GetTimeoutError:
            continue


def collect_jobs(jobs: list, stop) -> Iterator[tuple[bytes, JobMetadata]]:
    """Yield jobs in submission order, draining the group before reporting errors.

    On Ctrl-C, signal the workers and resume waiting for the same job. Let the
    archive save each returned tarball before propagating the interrupt.
    """
    errors = []
    interrupted = False
    index = 0
    while index < len(jobs):
        data_ref, metadata_ref = jobs[index]
        try:
            metadata = interruptible_get(metadata_ref)
            data = interruptible_get(data_ref)
        except KeyboardInterrupt:
            if interrupted:
                raise
            interrupted = True
            logger.info("Interrupt received | stopping {} remaining jobs", len(jobs) - index)
            request_stop(stop)
            continue  # The worker still owns its files until teardown and packaging finish.
        except ray.exceptions.RayError as exc:
            errors.append(exc)
        else:
            yield data, metadata
            if metadata.get("status") == "worker_error":
                errors.append(RuntimeError(f"{metadata['id']}: {metadata.get('error')}"))
        index += 1

    if interrupted:
        raise KeyboardInterrupt
    if errors:
        raise errors[0]
