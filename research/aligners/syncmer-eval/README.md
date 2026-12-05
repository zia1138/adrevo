# Strobealign syncmer evaluator

This harness evaluates a drop-in replacement for Strobealign's syncmer selector. It measures how much of a known alignment is covered by k-mers selected in both sequences, and how densely the selector samples k-mers. The benchmark exercises seed selection. Mapper-level speed and accuracy require a full Strobealign run.

## Run an evaluation

Run this command from the evaluator directory with uv and Pixi installed.

```sh
uv run --no-project --python '>=3.13' python evaluate.py run
```

The Python code uses the standard library. `--no-project` keeps uv from loading an enclosing Python project. Pixi uses this directory's `pixi.toml` and `pixi.lock` to provide Rust 1.97.0 on Apple Silicon macOS.

The default harness directory is `evo/`, so `run evo` is equivalent to `run`. Each evaluation rebuilds the harness from the current source in a temporary directory under `.build/`, runs the compatibility checks and benchmark in one invocation, and writes a fresh `results.json` beside `evaluate.py`.

## What goes where

| Path | Purpose |
| --- | --- |
| `evaluate.py` | CLI, Pixi build, runner input and output validation, baseline checks, and result writing. |
| `scoring.py` | Deterministic alignment generation and coverage and density calculations. |
| `evo/src/main.rs` | Rust runner. Checks the selector's Strobealign interface and returns selected k-mer starts for each input sequence. |
| `evo/src/seeding/syncmers.rs` | Candidate selector. Replace this file to evaluate a different algorithm. The initial copy comes from Strobealign commit `ed5f3b4`. |
| `evo/src/seeding/mod.rs`, `evo/src/seeding/hash.rs`, `evo/src/packed_seq.rs` | Harness module wiring, the upstream hash helper, and upstream packed sequence support. |
| `benchmark/cases.json.gz`, `benchmark/baseline.json` | Prepared alignments and the frozen baseline counts. |

The candidate must keep the public syncmer types and methods, emit ascending unique starts relative to its input, and preserve the canonical hash and orientation for each selected k-mer. The runner exercises ASCII input, packed input, packed slices, and reverse-complement symmetry. To verify a candidate in the full mapper, copy it over `src/seeding/syncmers.rs` in a separate Strobealign checkout and build that checkout with Pixi.

## Benchmark and results

The benchmark uses 144 pairs with 10 kb references. Nine cells cross three repeat fractions (0%, 20%, 50%) with three edit profiles. The runner selects k-mers from each sequence independently using `k=20`, `s=16`, and `t=3`.

- **Coverage** is the fraction of all alignment columns covered by at least one homologous exact k-mer selected in both sequences. Both selections must span the same consecutive columns. A matching k-mer at another repeat copy contributes coverage only if both selections are at that same locus.
- **Density** is the number of selected starts divided by the number of possible starts across the two ungapped sequences.
- **`combined_score`** is the mean of `coverage - 0.5 * density` across the nine cells after pooling counts within each cell. Higher is better. Each cell can lose at most one percentage point of baseline coverage and reach at most 105% of baseline density.

A successful result has `correct: true`, `error: null`, and a numeric `combined_score`. A failed evaluation exits with status 1 and writes `correct: false`, an error message, and `combined_score: -1.0`. Cell metrics and build and selection timings are included when available.

## Inspect or regenerate the benchmark

```sh
uv run --no-project --python '>=3.13' python evaluate.py inspect --case r00-mixed-000 --start 0 --width 100
uv run --no-project --python '>=3.13' python evaluate.py prepare
```

`inspect` takes a zero-based alignment column and prints both rows with their ungapped offsets. `prepare` regenerates the cases and measures the baseline using the local `evo/src/seeding/syncmers.rs` in place. The supplied benchmark is ready to use.
