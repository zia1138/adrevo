"""Coordinate cancellation and collect Ray results in submission order.

The driver sets a shared Ray actor's stop flag. Workers poll it while
running Harbor. The driver receives separate references for the job tarball
and metadata so it can inspect scores before fetching large artifacts.
"""

from collections.abc import Iterator

import ray
from loguru import logger

from adrevo.records import JobMetadata


@ray.remote(num_cpus=0)
class StopSignal:
    """One stop signal per planner, distiller or group of racing optimizers.

    Reserve no CPU so the driver can signal workers even when all CPUs are busy.
    """

    def __init__(self):
        self._is_set = False

    def set(self) -> None:
        self._is_set = True

    def is_set(self) -> bool:
        return self._is_set


def request_stop(stop_signal) -> None:
    """Wait for the actor to set the flag. Workers observe it on their next poll."""
    ray.get(stop_signal.set.remote())


def stop_requested(stop_signal) -> bool:
    """Read the driver's stop signal from a worker before launch and while Harbor runs."""
    return ray.get(stop_signal.is_set.remote())


def get_with_polling(ref):
    """Wait for a Ray result in 500 ms intervals so the driver can handle Ctrl-C.

    A poll timeout ends only this wait. Keep waiting for the same result
    and let KeyboardInterrupt and worker failures reach the caller.
    """
    while True:
        try:
            return ray.get(ref, timeout=0.5)
        except ray.exceptions.GetTimeoutError:
            continue


def collect_jobs(jobs: list, stop_signal) -> Iterator[tuple[bytes, JobMetadata]]:
    """Yield jobs in submission order, draining the group before reporting Ray errors.

    This generator fetches one job at a time as Archive.save_jobs consumes it.
    Return worker status unchanged so each role decides which results to retry.
    On Ctrl-C, signal the workers and resume waiting for the same job. Let the
    archive save each returned tarball before propagating the interrupt.
    """
    errors = []
    interrupted = False
    for index, (job_tar_ref, metadata_ref) in enumerate(jobs):
        while True:
            try:
                metadata = get_with_polling(metadata_ref)
                job_tar = get_with_polling(job_tar_ref)
            except KeyboardInterrupt:
                if interrupted:
                    raise
                interrupted = True
                logger.info("Interrupt received | stopping {} remaining jobs", len(jobs) - index)
                request_stop(stop_signal)
                # Wait for this same worker to finish teardown and packaging.
            except ray.exceptions.RayError as exc:
                errors.append(exc)
                break
            else:
                yield job_tar, metadata
                break

    if interrupted:
        raise KeyboardInterrupt
    if errors:
        raise errors[0]
