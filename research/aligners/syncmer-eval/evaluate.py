"""Build and score a complete Strobealign syncmer replacement."""

from argparse import ArgumentParser
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from scoring import CELLS, K, PAIRS_PER_CELL, Case, Counts, generate_cases, summarize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results.json"
BENCHMARK = ROOT / "benchmark"
CASES = BENCHMARK / "cases.json.gz"
BASELINE = BENCHMARK / "baseline.json"
BENCHMARK_VERSION = 1
BUILD_TIMEOUT = 120
BATCH_TIMEOUT = 30


def atomic_write(path: Path, contents: bytes) -> None:
    """Publish a complete file by replacing it from the same directory."""
    with NamedTemporaryFile(dir=path.parent, prefix=".tmp-", delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(contents)
            temp.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def json_bytes(value: dict, *, indent: int | None = None) -> bytes:
    return (json.dumps(value, allow_nan=False, indent=indent) + "\n").encode()


def failure(error: str) -> dict:
    return {"correct": False, "error": error, "combined_score": -1.0}


def command(
    args: list[str],
    *,
    stage: str,
    timeout: int,
    input_text: str | None = None,
) -> str:
    try:
        process = subprocess.run(
            args, cwd=ROOT, input=input_text, text=True, encoding="utf-8",
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"{stage} exceeded {timeout} seconds") from error
    except OSError as error:
        raise ValueError(f"{stage} could not start {args[0]}: {error}") from error
    if process.returncode != 0:
        detail = (process.stderr.strip() or process.stdout.strip())[-3500:]
        raise ValueError(f"{stage} exited with status {process.returncode}: {detail}")
    return process.stdout


def harness_directory(source: str) -> Path:
    relative = Path(source)
    directory = (ROOT / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not directory.is_relative_to(ROOT):
        raise ValueError("harness directory must be a project-relative path")
    return directory


def collect_starts(
    cases: list[Case], source: Path, timings: dict[str, float]
) -> dict[tuple[str, str], list[int]]:
    # Give the runner independent ungapped sequences and opaque IDs.
    # Keep the pairing and alignment coordinates on the Python side.
    records = [
        (case.id, representation, row.replace("-", ""))
        for case in cases
        for representation, row in (("packed", case.reference), ("ascii", case.mutant))
    ]
    random.Random(715).shuffle(records)
    expected = {
        str(index): (case_id, representation, len(sequence))
        for index, (case_id, representation, sequence) in enumerate(records)
    }
    batch = "".join(
        f"{index}\t{representation}\t{sequence}\n"
        for index, (_, representation, sequence) in enumerate(records)
    )
    build_directory = ROOT / ".build"
    build_directory.mkdir(exist_ok=True)
    # A fresh output path ensures this batch uses exactly the build from this run.
    with TemporaryDirectory(prefix="run-", dir=build_directory) as working:
        binary = Path(working) / "seedbench"
        started = perf_counter()
        try:
            command(
                ["pixi", "run", "--manifest-path", str(ROOT / "pixi.toml"),
                 "--locked", "--executable", "rustc", "--edition=2024", "-O",
                 str(source / "src/main.rs"), "-o", str(binary)],
                stage="Pixi build", timeout=BUILD_TIMEOUT,
            )
        finally:
            timings["build_sec"] = perf_counter() - started
        started = perf_counter()
        try:
            output = command(
                [str(binary)], stage="seed runner", timeout=BATCH_TIMEOUT, input_text=batch,
            )
        finally:
            timings["selection_sec"] = perf_counter() - started

    starts = {}
    for line in output.splitlines():
        opaque_id, separator, values = line.partition("\t")
        if not separator or opaque_id not in expected:
            raise ValueError(f"unexpected or duplicate seed runner row: {line[:80]!r}")
        # Consuming the ID lets us detect duplicate rows and tell which rows are missing.
        case_id, representation, length = expected.pop(opaque_id)
        try:
            positions = [int(value) for value in values.split(",")] if values else []
        except ValueError as error:
            raise ValueError(f"non-integer position for {case_id}/{representation}") from error
        if positions and (
            positions[0] < 0
            or positions[-1] + K > length
            or any(first >= second for first, second in zip(positions, positions[1:]))
        ):
            raise ValueError(f"invalid or unordered positions for {case_id}/{representation}")
        starts[case_id, representation] = positions
    if expected:
        case_id, representation, _ = next(iter(expected.values()))
        raise ValueError(f"seed runner omitted {case_id}/{representation}")
    return starts


def prepare() -> None:
    cases = generate_cases()
    counts = summarize(cases, collect_starts(cases, ROOT / "evo", {}))
    packed = gzip.compress(
        json.dumps([asdict(case) for case in cases], separators=(",", ":")).encode(),
        mtime=0,
    )
    baseline = {
        "version": BENCHMARK_VERSION,
        "cells": {cell: asdict(measurement) for cell, measurement in counts.items()},
    }
    BENCHMARK.mkdir(exist_ok=True)
    atomic_write(CASES, packed)
    atomic_write(BASELINE, json_bytes(baseline, indent=2))
    print(f"Prepared {len(cases)} pairs and froze the baseline in {BENCHMARK}")


def load_benchmark() -> tuple[list[Case], dict[str, Counts]]:
    try:
        baseline = json.loads(BASELINE.read_bytes())
        if baseline["version"] != BENCHMARK_VERSION:
            raise ValueError("benchmark version does not match")

        cases = [Case(**record) for record in json.loads(gzip.decompress(CASES.read_bytes()))]
        expected = {f"{cell}-{number:03d}": cell for cell in CELLS for number in range(PAIRS_PER_CELL)}
        if len(cases) != len(expected) or {case.id: case.cell for case in cases} != expected:
            raise ValueError("benchmark case IDs do not match the expected cells")
        if set(baseline["cells"]) != set(CELLS):
            raise ValueError("baseline cells do not match the benchmark")
        counts = {}
        for cell in CELLS:
            fields = baseline["cells"][cell]
            if any(type(value) is not int or value < 0 for value in fields.values()):
                raise ValueError(f"{cell} has invalid baseline counts")
            measurement = Counts(**fields)
            if not (0 < measurement.covered <= measurement.columns
                    and 0 < measurement.selected <= measurement.possible):
                raise ValueError(f"{cell} has invalid baseline rates")
            counts[cell] = measurement
    except (OSError, ValueError, EOFError, AttributeError, KeyError, TypeError) as error:
        raise ValueError(
            f"invalid prepared benchmark ({error}). Run prepare with your starting syncmers.rs."
        ) from error
    return cases, counts


def score(counts: dict[str, Counts], baseline: dict[str, Counts]) -> dict:
    diagnostics = {}
    failed_gates = []
    for cell, actual in counts.items():
        reference = baseline[cell]
        if (actual.columns, actual.possible) != (reference.columns, reference.possible):
            raise ValueError(f"{cell} does not match the baseline denominators")
        diagnostics[cell] = {
            **asdict(actual),
            "coverage": actual.coverage,
            "density": actual.density,
            "baseline_coverage": reference.coverage,
            "baseline_density": reference.density,
        }
        # Compare integer counts so equality at either per-cell limit passes exactly.
        if 100 * (reference.covered - actual.covered) > actual.columns:
            failed_gates.append(f"{cell} coverage {actual.coverage:.4f} vs {reference.coverage:.4f}")
        if 100 * actual.selected > 105 * reference.selected:
            failed_gates.append(f"{cell} density {actual.density:.4f} vs {reference.density:.4f}")

    if failed_gates:
        result = failure("baseline gate failed: " + ", ".join(failed_gates))
    else:
        combined = sum(cell.coverage - 0.5 * cell.density for cell in counts.values())
        result = {"correct": True, "error": None, "combined_score": combined / len(counts)}
    return {**result, "cells": diagnostics}


def run(source: str) -> int:
    # If this run is interrupted, readers can still tell that its score is invalid.
    atomic_write(RESULTS, json_bytes(failure("evaluation started but did not finish")))
    timings = {}
    try:
        cases, baseline = load_benchmark()
        positions = collect_starts(cases, harness_directory(source), timings)
        result = score(summarize(cases, positions), baseline)
    except (OSError, ValueError) as error:
        result = failure(str(error))
    atomic_write(RESULTS, json_bytes({**result, **timings}, indent=2))
    if not result["correct"]:
        print(result["error"], file=sys.stderr)
        return 1
    print(f"combined_score = {result['combined_score']:.8f}")
    return 0


def inspect(case_id: str, start: int, width: int) -> None:
    cases, _ = load_benchmark()
    case = next((case for case in cases if case.id == case_id), None)
    if case is None:
        raise ValueError(f"unknown case {case_id!r}. Try {cases[0].id}.")
    if not 0 <= start < len(case.reference) or width <= 0:
        raise ValueError("start must be an alignment column and width must be positive")
    stop = min(start + width, len(case.reference))
    reference, mutant = case.reference[start:stop], case.mutant[start:stop]
    markers = "".join(
        "|" if a == b else " " if "-" in (a, b) else "."
        for a, b in zip(reference, mutant, strict=True)
    )
    ref_offset = start - case.reference.count("-", 0, start)
    mut_offset = start - case.mutant.count("-", 0, start)
    print(f"{case.id} columns [{start}, {stop})")
    print(f"reference {ref_offset:5d} {reference}")
    print(f"                {markers}")
    print(f"mutant    {mut_offset:5d} {mutant}")


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    score_parser = subcommands.add_parser("run", help="build the candidate and write results.json")
    score_parser.add_argument("source", nargs="?", default="evo", help="relative harness directory")
    subcommands.add_parser("prepare", help="generate the benchmark and score the local starting module")
    inspect_parser = subcommands.add_parser("inspect", help="print part of a prepared alignment")
    inspect_parser.add_argument("--case", required=True)
    inspect_parser.add_argument("--start", type=int, default=0)
    inspect_parser.add_argument("--width", type=int, default=100)
    args = parser.parse_args()
    try:
        match args.command:
            case "run":
                return run(args.source)
            case "prepare":
                prepare()
            case "inspect":
                inspect(args.case, args.start, args.width)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
