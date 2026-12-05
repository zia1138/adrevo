"""Deterministic alignments and coverage in ground-truth coordinates."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import groupby
import random

K = 20
REFERENCE_LENGTH = 10_000
PAIRS_PER_CELL = 16
REPEAT_FRACTIONS = (0, 20, 50)
# Per unconsumed reference base, in thousandths.
EDIT_PROFILES = {
    "identity": (0, 0, 0),
    "mixed": (10, 2, 2),
    "high-mixed": (40, 10, 10),
}
CELLS = tuple(
    f"r{repeat:02d}-{profile}"
    for repeat in REPEAT_FRACTIONS
    for profile in EDIT_PROFILES
)
BASES = "ACGT"
GAP = "-"


@dataclass(frozen=True)
class Case:
    """A pair of gapped alignment rows and their gap-free exact matches."""

    id: str
    cell: str
    reference: str
    mutant: str
    # Reference offset, mutant offset, alignment column, length.
    runs: list[tuple[int, int, int, int]]


@dataclass
class Counts:
    """Totals pooled across all sequence pairs in one benchmark cell."""

    covered: int = 0
    columns: int = 0
    selected: int = 0
    possible: int = 0

    @property
    def coverage(self) -> float:
        return self.covered / self.columns

    @property
    def density(self) -> float:
        return self.selected / self.possible


def exact_runs(reference: str, mutant: str) -> list[tuple[int, int, int, int]]:
    """Find maximal runs of matching bases in the two gapped rows."""
    runs = []
    # Ungapped offsets advance only when their own row consumes a base.
    ref_offset = mut_offset = column = 0
    for match, group in groupby(
        zip(reference, mutant, strict=True),
        key=lambda pair: pair[0] == pair[1] != GAP,
    ):
        if match:
            length = sum(1 for _ in group)
            runs.append((ref_offset, mut_offset, column, length))
            ref_offset += length
            mut_offset += length
            column += length
        else:
            for ref_base, mut_base in group:
                if ref_base == mut_base == GAP:
                    raise ValueError("alignment contains a double gap")
                ref_offset += ref_base != GAP
                mut_offset += mut_base != GAP
                column += 1
    return runs


def covered_columns(
    runs: list[tuple[int, int, int, int]],
    reference_starts: list[int],
    mutant_starts: list[int],
    k: int,
) -> int:
    """Intersect homologous starts and count the union of their alignment spans."""
    mutant_positions = set(mutant_starts)
    covered = end_of_coverage = ref_index = 0
    for ref_offset, mut_offset, column, length in runs:
        if length < k:
            continue
        # A k-mer must fit entirely inside the run to be an exact homologous match.
        first = bisect_left(reference_starts, ref_offset, lo=ref_index)
        ref_index = bisect_left(reference_starts, ref_offset + length - k + 1, lo=first)
        for index in range(first, ref_index):
            offset = reference_starts[index] - ref_offset
            # The same offset into this run identifies the homologous mutant start.
            if mut_offset + offset in mutant_positions:
                start = column + offset
                end = start + k
                # Starts arrive in column order. Count only newly covered columns.
                covered += end - max(start, end_of_coverage)
                end_of_coverage = end
    return covered


def summarize(
    cases: list[Case], starts: dict[tuple[str, str], list[int]]
) -> dict[str, Counts]:
    counts = {cell: Counts() for cell in CELLS}
    for case in cases:
        reference = starts[case.id, "packed"]
        mutant = starts[case.id, "ascii"]
        cell = counts[case.cell]
        cell.covered += covered_columns(case.runs, reference, mutant, K)
        cell.columns += len(case.reference)
        cell.selected += len(reference) + len(mutant)
        cell.possible += sum(
            max(0, len(row) - row.count(GAP) - K + 1)
            for row in (case.reference, case.mutant)
        )
    return counts


def make_reference(rng: random.Random, repeat: int) -> str:
    blocks = [pick_bases(rng, 100) for _ in range(REFERENCE_LENGTH // 100)]
    if repeat:
        templates = [
            pick_bases(rng, 100),
            pick_bases(rng, 100),
            pick_bases(rng, 5) * 20,
            pick_bases(rng, 10) * 10,
        ]
        for index, block in enumerate(rng.sample(range(len(blocks)), repeat)):
            blocks[block] = templates[index % len(templates)]
    return "".join(blocks)


def pick_bases(rng: random.Random, length: int) -> str:
    return "".join(rng.choices(BASES, k=length))


def mutate(
    reference: str, rng: random.Random, rates: tuple[int, int, int]
) -> tuple[str, str]:
    substitutions, insertions, deletions = rates
    if not any(rates):
        return reference, reference
    ref_row, mutant_row = [], []
    position = 0
    while position < len(reference):
        # An insertion adds alignment columns before consuming the next reference base.
        if rng.randrange(1000) < insertions:
            length = rng.randint(1, 3)
            ref_row.append(GAP * length)
            mutant_row.append(pick_bases(rng, length))
        edit = rng.randrange(1000)
        length = 1
        if edit < deletions:
            length = min(rng.randint(1, 3), len(reference) - position)
            mutant_row.append(GAP * length)
        elif edit < deletions + substitutions:
            mutant_row.append(rng.choice(BASES.replace(reference[position], "")))
        else:
            mutant_row.append(reference[position])
        ref_row.append(reference[position:position + length])
        position += length
    return "".join(ref_row), "".join(mutant_row)


def generate_cases() -> list[Case]:
    cases = []
    seeds = random.Random(20261204)
    for repeat in REPEAT_FRACTIONS:
        for profile, rates in EDIT_PROFILES.items():
            cell = f"r{repeat:02d}-{profile}"
            for index in range(PAIRS_PER_CELL):
                rng = random.Random(seeds.getrandbits(64))
                ref_row, mut_row = mutate(make_reference(rng, repeat), rng, rates)
                runs = [run for run in exact_runs(ref_row, mut_row) if run[3] >= K]
                cases.append(Case(f"{cell}-{index:03d}", cell, ref_row, mut_row, runs))
    return cases
