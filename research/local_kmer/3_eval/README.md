# Local 21-mer selection evaluation

This repository evaluates one narrowly defined research question: how much
homologous sequence is covered by independently selected exact 21-mer anchors,
at a fixed cost for stored seed occurrences. It is a seed-selection experiment,
not an alignment, mapping-accuracy, or end-to-end speed benchmark.

## Setup and commands

Python 3.12 and Typer are pinned by `pyproject.toml` and `uv.lock`. A C++17
compiler is also required. No data are downloaded.

```bash
uv sync
uv run prepare.py
uv run python evaluate.py tune-baseline baseline_method
uv run python evaluate.py run baseline_method
uv run python evaluate.py run new_algorithm
uv run python -m unittest discover -s tests -v
```

`prepare.py` generates reusable deterministic resources in `data/`. A second
call validates and reuses a complete preparation; it refuses an incomplete
directory. Another location can be prepared with `--data-dir PATH`. Evaluation
never generates missing data.

Every evaluation atomically replaces root-level `results.json`. **Minimize
`combined_score`**. For a valid selector it is exactly the mean pair loss

```text
(H - C) / H + (nX + nY) / (NX + NY).
```

Here `C` is union coverage by exact, fully homologous anchors and `H` includes
all retained ancestral bases, including substitutions. Both inputs' selected
occurrences pay density cost. Invalid implementations receive the finite,
strictly noncompetitive score `3.0`; valid losses are in `[0, 2]`.

## Algorithm interface

An implementation directory contains `implementation.json`, with an optional
`build` argument array and required `run` argument array. Only `{impl}`,
`{build_dir}`, `{input}`, `{output}`, and `{python}` are expanded. Commands run
directly without a shell and with the implementation directory as working
directory. See `new_algorithm/` for the editable starting point.

Input is one nonempty uppercase DNA string per LF-terminated line. Output has
exactly one LF-terminated line per input: zero or more space-separated unique
decimal starts of complete 21-mers. A blank line is a valid empty selection.

The decision for each occurrence must be a deterministic function of its
centered 61-symbol neighborhood: the 21-mer plus at most 20 bases per side and
an implicit distinguished boundary outside the string. It may not use absolute
phase, sequence identity, partner or map information, mutation history, batch
order, or global sequence preprocessing. The evaluator checks every occurrence
against all 1,267,906 distinct prepared semantic neighborhoods and repeats the
original batch in reverse order.

## Baseline, uncertainty, and interpretation

The baseline is the specified forward closed-syncmer selector using full
SHA-256 digest order, lexicographic collision resolution, and leftmost equal
minimum. Tuning evaluates only `s = 7,9,11,13,15,17,19`, requires every setting
to pass all checks, chooses the lowest mean loss (exact ties choose smaller
`s`), and freezes the winner. The initial `new_algorithm/` implements that
winner; it is intended to be replaced without evaluator changes.

The evaluator reports a 2,000-sample percentile interval, resampling 32
reference replicate groups within each composition and keeping their three
descendants together. If a compatible baseline reference exists, candidate
minus baseline differences use identical resampling indices. Improvement is
supported only if the paired interval's upper endpoint is strictly below zero.
Baseline comparison is diagnostic and never changes the standalone score.

`minimizer/` is an additional scoreable ordinary minimizer implementation. It
uses forward 21-mers, SHA-256 rank with lexicographic collision resolution,
leftmost ties, and `window=11`. Each minimum from every complete window is
selected; the window is capped at 21 so every decision stays within the
experiment's 20-base flank allowance. Change `minimizer/config.json` to use a
different fixed window in `[1,21]`, then score it with:

```bash
uv run python evaluate.py run minimizer
```

Current measured baseline (`s=9`, Apple arm64 workstation):

- mean loss / combined score: `0.4584603071479083`
- mean coverage fraction: `0.7029839829631664`
- mean seed density: `0.16144429011107478`
- grouped 95% interval: `[0.45447894841733955, 0.46242478917211605]`
- first original batch: about `0.82 s`; build: about `0.49 s`; mandatory
  checks: about `24.4 s`; complete evaluation: about `26.2 s`

Timings are diagnostic and vary by machine. The result measures synthetic
exact-seed coverage at occurrence cost under the nine specified conditions. It
does not establish organism-specific generalization, repeat disambiguation,
mapping accuracy, memory use, or practical mapper speed.

## Verification evidence

`tests/test_environment.py` independently checks metric examples, mean-of-ratios
aggregation, interval union, explicit homology through substitutions and indels,
repeat-copy rejection, grouped paired bootstrap behavior, output transport and
failure penalties, locality/order negative controls, crash/build/timeout paths,
SHA-256 vectors and fixture s-mers, and native selections against a Python
closed-syncmer oracle for every permitted `s`. Preparation was independently
repeated and all seven generated resources compared byte-for-byte. The tuned
baseline and initial candidate have identical scientific metrics and a paired
difference interval of `[0, 0]`, as expected.
