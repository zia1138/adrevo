"""Pure scoring and resampling functions for the local 21-mer experiment."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

K = 21


def homologous_anchors(
    x: str, y: str, mapping: Sequence[int], selected_x: set[int], selected_y: set[int]
) -> list[tuple[int, int]]:
    """Return selected exact seeds whose full interval follows the ancestry map."""
    anchors: list[tuple[int, int]] = []
    for i in sorted(selected_x):
        j = mapping[i]
        if j < 0 or j not in selected_y or x[i : i + K] != y[j : j + K]:
            continue
        if all(mapping[i + a] == j + a for a in range(K)):
            anchors.append((i, j))
    return anchors


def interval_union_length(starts: Sequence[int], width: int = K) -> int:
    """Length of the union of equal-width half-open intervals."""
    if not starts:
        return 0
    ordered = sorted(starts)
    total = 0
    left, right = ordered[0], ordered[0] + width
    for start in ordered[1:]:
        end = start + width
        if start > right:
            total += right - left
            left, right = start, end
        else:
            right = max(right, end)
    return total + right - left


def score_pair(
    x: str,
    y: str,
    mapping: Sequence[int],
    selected_x: set[int],
    selected_y: set[int],
) -> dict:
    anchors = homologous_anchors(x, y, mapping, selected_x, selected_y)
    covered = interval_union_length([i for i, _ in anchors])
    homologous = sum(value >= 0 for value in mapping)
    nx, ny = len(x) - K + 1, len(y) - K + 1
    coverage = covered / homologous
    uncovered = (homologous - covered) / homologous
    density = (len(selected_x) + len(selected_y)) / (nx + ny)
    return {
        "NX": nx,
        "NY": ny,
        "nX": len(selected_x),
        "nY": len(selected_y),
        "H": homologous,
        "C": covered,
        "anchor_count": len(anchors),
        "anchors": anchors,
        "coverage_fraction": coverage,
        "uncovered_fraction": uncovered,
        "density": density,
        "loss": uncovered + density,
    }


def fixture_oracle(
    x: str,
    y: str,
    mapping: Sequence[int],
    selected_x: set[int],
    selected_y: set[int],
) -> tuple[list[tuple[int, int]], int]:
    """Deliberately simple all-pairs oracle, independent of production scoring."""
    anchors: list[tuple[int, int]] = []
    covered = [False] * len(x)
    for i in sorted(selected_x):
        for j in sorted(selected_y):
            if x[i : i + K] != y[j : j + K]:
                continue
            if all(mapping[i + a] == j + a for a in range(K)):
                anchors.append((i, j))
                for pos in range(i, i + K):
                    covered[pos] = True
    return anchors, sum(covered)


def aggregate(pair_metrics: Sequence[dict]) -> dict:
    count = len(pair_metrics)
    if not count:
        raise ValueError("cannot aggregate no pairs")
    mean = lambda key: math.fsum(row[key] for row in pair_metrics) / count
    return {
        "mean_loss": mean("loss"),
        "mean_coverage_fraction": mean("coverage_fraction"),
        "mean_uncovered_fraction": mean("uncovered_fraction"),
        "mean_seed_density": mean("density"),
        "total_seed_records": sum(row["nX"] + row["nY"] for row in pair_metrics),
        "total_homologous_bases": sum(row["H"] for row in pair_metrics),
        "total_covered_bases": sum(row["C"] for row in pair_metrics),
        "total_anchors": sum(row["anchor_count"] for row in pair_metrics),
    }


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def grouped_bootstrap(
    losses: Sequence[float], other_losses: Sequence[float] | None = None, n: int = 2000
) -> tuple[float, float]:
    """Resample replicate groups within composition, preserving their 3 rates."""
    if len(losses) != 288 or (other_losses is not None and len(other_losses) != 288):
        raise ValueError("bootstrap requires 288 losses in (composition, replicate, rate) order")
    rng = random.Random(300000)
    estimates: list[float] = []
    for _ in range(n):
        indices: list[int] = []
        for c in range(3):
            for _draw in range(32):
                r = int(rng.random() * 32)
                indices.extend((c * 96 + r * 3 + t for t in range(3)))
        if other_losses is None:
            estimates.append(math.fsum(losses[i] for i in indices) / 288)
        else:
            estimates.append(math.fsum(losses[i] - other_losses[i] for i in indices) / 288)
    return percentile(estimates, 0.025), percentile(estimates, 0.975)
