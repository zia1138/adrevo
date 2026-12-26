"""Coordinate cancellation and collect Ray results in submission order.

Each worker returns two references, one for the job tarball and one for
metadata. The driver can inspect scores before fetching large artifacts.
"""

from collections.abc import Iterator
from contextlib import suppress

import ray
from loguru import logger

from adrevo.records import JobMetadata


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


def cancellation_requested(stop) -> bool:
    """Poll the race actor from a worker while its Harbor process runs."""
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


def cancel_and_collect(jobs: list) -> Iterator[tuple[bytes, JobMetadata]]:
    """Stop outstanding workers and recover finished peers during exceptional shutdown."""
    for _, metadata_ref in jobs:
        with suppress(ray.exceptions.RayError):
            ray.cancel(metadata_ref, force=False)

    # Wait for each worker's cleanup. A cancelled task has no return value.
    logger.info("Waiting for Ray workers to finish cancellation and return available results")
    for data_ref, metadata_ref in jobs:
        with suppress(ray.exceptions.RayError):
            yield interruptible_get(data_ref), interruptible_get(metadata_ref)


def collect_jobs(jobs: list) -> Iterator[tuple[bytes, JobMetadata]]:
    """Stream submitted jobs in worker order. Report failures after saving peers."""
    errors = []
    for index, (data_ref, metadata_ref) in enumerate(jobs):
        try:
            metadata = interruptible_get(metadata_ref)
            data = interruptible_get(data_ref)
        except KeyboardInterrupt:
            logger.info(
                "Interrupt received during collection | cancelling {} remaining jobs",
                len(jobs) - index,
            )
            yield from cancel_and_collect(jobs[index:])
            raise
        except ray.exceptions.RayError as exc:
            errors.append(exc)
            continue

        yield data, metadata
        if metadata.get("status") == "worker_error":
            errors.append(RuntimeError(f"{metadata['id']}: {metadata.get('error')}"))

    if errors:
        raise errors[0]
