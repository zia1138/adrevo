"""Build, validate, and score selectors for the fixed local 21-mer experiment."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import typer

from metrics import aggregate, fixture_oracle, grouped_bootstrap, score_pair
from prepare import REQUIRED, validate_prepared

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results.json"
WORK = ROOT / ".eval_work"
REPORTS = ROOT / "reports"
LIMIT_SECONDS = 600.0
OUTPUT_LIMIT = 1 << 30
app = typer.Typer(add_completion=False, no_args_is_help=True)

CHECK_FIELDS = ("occurrence_valid", "local_selection_valid", "repeat_order_valid", "anchor_coverage_valid")
METRIC_FIELDS = (
    "mean_loss", "mean_coverage_fraction", "mean_uncovered_fraction", "mean_seed_density",
    "total_seed_records", "total_homologous_bases", "total_covered_bases", "total_anchors",
    "pair_metrics", "cell_metrics", "loss_ci95", "runtime_seconds", "build_seconds",
    "check_seconds", "evaluation_seconds",
)


class EvaluationError(RuntimeError):
    pass


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, allow_nan=False); handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try: os.unlink(temporary)
        except FileNotFoundError: pass
        raise


def empty_result(implementation: str | None, error: str) -> dict:
    result: dict[str, Any] = {
        "correct": False, "error": error, "combined_score": 3.0,
        **{field: None for field in CHECK_FIELDS}, **{field: None for field in METRIC_FIELDS},
        "baseline_s": None, "candidate_minus_baseline_mean_loss": None,
        "difference_ci95": None, "improvement_supported": None,
        "implementation": implementation, "configuration": None, "evaluation_metadata": None,
    }
    return result


def fingerprint(data_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in ("manifest.json", "sequences.txt", "pairs.json"):
        with (data_dir / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()


def expand(arguments: list[str], values: dict[str, str]) -> list[str]:
    allowed = {"{impl}", "{build_dir}", "{input}", "{output}", "{python}"}
    expanded: list[str] = []
    for argument in arguments:
        unknown = [part for part in argument.split("{")[1:] if "{" + part.split("}")[0] + "}" not in allowed]
        if unknown: raise EvaluationError(f"unknown implementation placeholder in {argument!r}")
        for key, value in values.items(): argument = argument.replace("{" + key + "}", value)
        if "{" in argument or "}" in argument: raise EvaluationError(f"unexpanded placeholder in {argument!r}")
        expanded.append(argument)
    return expanded


def controlled_process(command: list[str], cwd: Path, output: Path | None = None) -> float:
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = "1"
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=cwd, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while process.poll() is None:
            elapsed = time.perf_counter() - started
            if elapsed > LIMIT_SECONDS:
                process.terminate()
                try: process.communicate(timeout=5)
                except subprocess.TimeoutExpired: process.kill(); process.communicate()
                raise EvaluationError(f"command timed out after {LIMIT_SECONDS:g}s")
            if output is not None and output.exists() and output.stat().st_size > OUTPUT_LIMIT:
                process.terminate()
                try: process.communicate(timeout=5)
                except subprocess.TimeoutExpired: process.kill(); process.communicate()
                raise EvaluationError("algorithm output exceeded 1 GiB")
            time.sleep(0.05)
        stdout, stderr = process.communicate()
    except BaseException:
        if process.poll() is None: process.kill()
        process.communicate()
        raise
    if process.returncode:
        message = stderr.decode(errors="replace")[-2000:]
        raise EvaluationError(f"command exited {process.returncode}: {message}")
    return time.perf_counter() - started


def parse_output(path: Path, sequences: list[str], centers: list[int] | None = None) -> list[Any]:
    if not path.exists(): raise EvaluationError(f"missing output file {path.name}")
    if path.stat().st_size > OUTPUT_LIMIT: raise EvaluationError("algorithm output exceeded 1 GiB")
    parsed: list[Any] = []
    # Disable universal-newline translation so CRLF cannot masquerade as the
    # required LF-only transport format.
    with path.open(newline="") as handle:
        for line_number, sequence in enumerate(sequences):
            line = handle.readline()
            if line == "": raise EvaluationError(f"missing output line {line_number}")
            if not line.endswith("\n"): raise EvaluationError(f"output line {line_number} is not LF-terminated")
            if "\r" in line: raise EvaluationError(f"carriage return on output line {line_number}")
            tokens = line[:-1].split()
            values: list[int] = []
            for token in tokens:
                if not token.isascii() or not token.isdecimal():
                    raise EvaluationError(f"malformed position {token!r} on output line {line_number}")
                value = int(token)
                if value > len(sequence) - 21:
                    raise EvaluationError(f"out-of-range position {value} on output line {line_number}")
                values.append(value)
            if len(values) != len(set(values)):
                raise EvaluationError(f"duplicate position on output line {line_number}")
            parsed.append(set(values) if centers is None else centers[line_number] in set(values))
        if handle.readline() != "": raise EvaluationError("extra output lines")
    return parsed


def load_manifest(implementation: Path) -> tuple[dict, dict]:
    try:
        manifest = json.loads((implementation / "implementation.json").read_text())
        config = json.loads((implementation / "config.json").read_text()) if (implementation / "config.json").exists() else None
    except (OSError, json.JSONDecodeError) as error: raise EvaluationError(f"invalid implementation metadata: {error}") from error
    if not isinstance(manifest.get("run"), list) or not all(isinstance(x, str) for x in manifest["run"]):
        raise EvaluationError("implementation.json requires a string-array run command")
    if "build" in manifest and (not isinstance(manifest["build"], list) or not all(isinstance(x, str) for x in manifest["build"])):
        raise EvaluationError("build must be a string array")
    return manifest, config


def compiler_version(command: list[str] | None) -> str | None:
    if not command: return None
    try: return subprocess.run([command[0], "--version"], text=True, capture_output=True, timeout=10).stdout.splitlines()[0]
    except Exception: return None


def run_algorithm(run_template: list[str], values: dict[str, str], cwd: Path, input_path: Path, output_path: Path) -> float:
    values = {**values, "input": str(input_path.resolve()), "output": str(output_path.resolve())}
    return controlled_process(expand(run_template, values), cwd, output_path)


def cell_aggregates(rows: list[dict]) -> list[dict]:
    result = []
    for c in range(3):
        for t in range(3):
            chosen = [row for row in rows if row["c"] == c and row["t"] == t]
            result.append({"c": c, "t": t, **aggregate(chosen)})
    return result


def local_membership_agrees(
    original: list[set[int]], sequence_starts: list[list[int]], center_selected: list[bool]
) -> bool:
    """Compare every selected and unselected occurrence with its isolated probe."""
    return all(
        all((start in original[line]) == center_selected[identifier]
            for start, identifier in enumerate(identifiers))
        for line, identifiers in enumerate(sequence_starts)
    )


def baseline_comparison(result: dict, data_fingerprint: str) -> None:
    path = REPORTS / "baseline_reference.json"
    if not path.exists(): return
    try: baseline = json.loads(path.read_text())
    except Exception: return
    if baseline.get("data_fingerprint") != data_fingerprint: return
    baseline_losses = baseline.get("pair_losses")
    candidate_losses = [row["loss"] for row in result["pair_metrics"]]
    if not isinstance(baseline_losses, list) or len(baseline_losses) != 288: return
    difference = math.fsum(a - b for a, b in zip(candidate_losses, baseline_losses, strict=True)) / 288
    interval = grouped_bootstrap(candidate_losses, baseline_losses)
    result.update({"baseline_s": baseline.get("chosen_s"), "candidate_minus_baseline_mean_loss": difference,
                   "difference_ci95": list(interval), "improvement_supported": interval[1] < 0})


def evaluate_one(implementation: Path, data_dir: Path, *, build: bool = True) -> dict:
    started = time.perf_counter()
    implementation = implementation.resolve(); data_dir = data_dir.resolve()
    validate_prepared(data_dir, deep=False)
    data_fingerprint = fingerprint(data_dir)
    manifest, config = load_manifest(implementation)
    build_dir = WORK / "build"; build_dir.mkdir(parents=True, exist_ok=True)
    values = {"impl": str(implementation), "build_dir": str(build_dir.resolve()), "python": sys.executable,
              "input": "", "output": ""}
    build_command = expand(manifest.get("build", []), values) if manifest.get("build") else None
    build_seconds = controlled_process(build_command, implementation) if build and build_command else 0.0

    sequences = (data_dir / "sequences.txt").read_text().splitlines()
    pairs = json.loads((data_dir / "pairs.json").read_text())
    original_output = WORK / "original.out"
    runtime = run_algorithm(manifest["run"], values, implementation, data_dir / "sequences.txt", original_output)
    original = parse_output(original_output, sequences)
    occurrence_valid = True

    check_started = time.perf_counter()
    reversed_input = WORK / "reversed.txt"
    reversed_input.write_text("".join(sequence + "\n" for sequence in reversed(sequences)))
    reversed_output = WORK / "reversed.out"
    run_algorithm(manifest["run"], values, implementation, reversed_input, reversed_output)
    reverse_sets = parse_output(reversed_output, list(reversed(sequences)))
    repeat_order_valid = original == list(reversed(reverse_sets))

    neighborhood_index = json.loads((data_dir / "neighborhood_index.json").read_text())
    neighborhood_sequences = (data_dir / "neighborhoods.txt").read_text().splitlines()
    centers = [row["center"] for row in neighborhood_index["neighborhoods"]]
    neighborhood_output = WORK / "neighborhood.out"
    run_algorithm(manifest["run"], values, implementation, data_dir / "neighborhoods.txt", neighborhood_output)
    center_selected = parse_output(neighborhood_output, neighborhood_sequences, centers)
    local_selection_valid = local_membership_agrees(
        original, neighborhood_index["sequence_starts"], center_selected
    )

    fixture_sequences = (data_dir / "fixtures.txt").read_text().splitlines()
    fixtures = json.loads((data_dir / "fixtures.json").read_text())
    fixture_output = WORK / "fixture.out"
    run_algorithm(manifest["run"], values, implementation, data_dir / "fixtures.txt", fixture_output)
    fixture_sets = parse_output(fixture_output, fixture_sequences)
    anchor_coverage_valid = True
    for fixture in fixtures:
        x_line, y_line = fixture["x_line"], fixture["y_line"]
        x, y, mapping = fixture_sequences[x_line], fixture_sequences[y_line], fixture["map"]
        production = score_pair(x, y, mapping, fixture_sets[x_line], fixture_sets[y_line])
        oracle_anchors, oracle_covered = fixture_oracle(x, y, mapping, fixture_sets[x_line], fixture_sets[y_line])
        if production["anchors"] != oracle_anchors or production["C"] != oracle_covered:
            anchor_coverage_valid = False; break
    check_seconds = time.perf_counter() - check_started

    pair_metrics: list[dict] = []
    for pair in pairs:
        metric = score_pair(sequences[pair["x_line"]], sequences[pair["y_line"]], pair["map"],
                            original[pair["x_line"]], original[pair["y_line"]])
        metric.pop("anchors")
        metric = {"c": pair["c"], "r": pair["r"], "t": pair["t"], **metric}
        pair_metrics.append(metric)
    summary = aggregate(pair_metrics)
    checks = {"occurrence_valid": occurrence_valid, "local_selection_valid": local_selection_valid,
              "repeat_order_valid": repeat_order_valid, "anchor_coverage_valid": anchor_coverage_valid}
    correct = all(checks.values())
    result = empty_result(str(implementation), "mandatory check failed" if not correct else "")
    result.update(summary)
    result.update({"correct": correct, "error": None if correct else "mandatory check failed",
                   "combined_score": summary["mean_loss"] if correct else 3.0, **checks,
                   "pair_metrics": pair_metrics, "cell_metrics": cell_aggregates(pair_metrics),
                   "loss_ci95": list(grouped_bootstrap([row["loss"] for row in pair_metrics])),
                   "runtime_seconds": runtime, "build_seconds": build_seconds, "check_seconds": check_seconds,
                   "configuration": config,
                   "evaluation_metadata": {"data_fingerprint": data_fingerprint, "data_manifest": json.loads((data_dir / "manifest.json").read_text()),
                       "platform": platform.platform(), "machine": platform.machine(), "python": sys.version,
                       "compiler": compiler_version(build_command), "build_command": build_command,
                       "limits": {"seconds_per_process": LIMIT_SECONDS, "output_bytes": OUTPUT_LIMIT}}})
    result["evaluation_seconds"] = time.perf_counter() - started
    baseline_comparison(result, data_fingerprint)
    return result


def prepare_command_start(implementation: Path) -> None:
    atomic_json(RESULTS, empty_result(str(implementation.resolve()), "evaluation started but did not complete"))
    if WORK.exists(): shutil.rmtree(WORK)
    WORK.mkdir()


@app.command("run")
def run_command(
    implementation_directory: Path,
    data_dir: Path = typer.Option(ROOT / "data", "--data-dir"),
) -> None:
    prepare_command_start(implementation_directory)
    try:
        result = evaluate_one(implementation_directory, data_dir)
    except KeyboardInterrupt:
        atomic_json(RESULTS, empty_result(str(implementation_directory.resolve()), "evaluation interrupted")); raise
    except Exception as error:
        result = empty_result(str(implementation_directory.resolve()), f"{type(error).__name__}: {error}")
    atomic_json(RESULTS, result)
    typer.echo(f"combined_score={result['combined_score']:.12g} correct={result['correct']}")


@app.command("tune-baseline")
def tune_baseline(
    implementation_directory: Path,
    data_dir: Path = typer.Option(ROOT / "data", "--data-dir"),
) -> None:
    implementation = implementation_directory.resolve()
    prepare_command_start(implementation); REPORTS.mkdir(exist_ok=True)
    config_path = implementation / "config.json"
    try:
        manifest, _ = load_manifest(implementation)
        build_dir = WORK / "build"; build_dir.mkdir(exist_ok=True)
        values = {"impl": str(implementation), "build_dir": str(build_dir.resolve()), "python": sys.executable,
                  "input": "", "output": ""}
        build_command = expand(manifest.get("build", []), values) if manifest.get("build") else None
        if build_command: controlled_process(build_command, implementation)
        reports: list[tuple[int, dict]] = []
        for s in (7, 9, 11, 13, 15, 17, 19):
            atomic_json(config_path, {"s": s})
            result = evaluate_one(implementation, data_dir, build=False)
            atomic_json(REPORTS / f"baseline_s{s}.json", result)
            if not result["correct"]: raise EvaluationError(f"baseline s={s} failed checks")
            reports.append((s, result))
        chosen_s, winner = min(reports, key=lambda item: (item[1]["mean_loss"], item[0]))
        atomic_json(config_path, {"s": chosen_s})
        reference = {"chosen_s": chosen_s, "selection_criterion": "smallest mean_loss; exact ties choose smaller s",
                     "data_fingerprint": winner["evaluation_metadata"]["data_fingerprint"],
                     "input_metadata": winner["evaluation_metadata"]["data_manifest"],
                     "pair_losses": [row["loss"] for row in winner["pair_metrics"]],
                     "checks": {field: winner[field] for field in CHECK_FIELDS}, "result": winner}
        atomic_json(REPORTS / "baseline_reference.json", reference)
        winner["baseline_s"] = chosen_s
        atomic_json(RESULTS, winner)
        typer.echo(f"chosen s={chosen_s}, mean_loss={winner['mean_loss']:.12g}")
    except Exception as error:
        result = empty_result(str(implementation), f"{type(error).__name__}: {error}")
        atomic_json(RESULTS, result)
        typer.echo(f"tuning failed: {result['error']}")


if __name__ == "__main__":
    app()
