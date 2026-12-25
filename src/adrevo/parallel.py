"""Coordinate cancellation and collect Ray results in submission order.

Each worker returns two references, one for the trial tarball and one for
metadata. The driver can inspect scores before fetching large artifacts.
"""

from collections.abc import Iterator
from contextlib import suppress

import ray

from adrevo.records import TrialMetadata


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
