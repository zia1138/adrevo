# Evaluation implementation plan

## Scope and scientific contract

Implement only the experiment in `RESEARCH_PLAN.md`: independently select forward, contiguous 21-mer occurrences in 288 synthetic reference/descendant pairs. Decisions are deterministic functions of the centered 61-symbol neighborhood (21 bases plus at most 20 on each side), with a distinguished boundary symbol. No partner, coordinate phase, sequence identity, mutation history, or global sequence preprocessing may determine selection. Do not add mapping, alignment, other datasets, generalization tests, or competing baseline families.

The folder contains the research plan and background review, but no code or data. The review's “Syncmers” section motivates the specified closed-syncmer baseline through context-independent conservation. Its other methods are context, not additional experiments. The initial editable algorithm will be a copy of the selected closed-syncmer implementation; discovering a new selector is subsequent work.

## Files and dependencies

Use Python 3.12, its standard library, Typer, and a C++17 compiler. Pin Python dependencies in `pyproject.toml` and `uv.lock`. No network data, GPU, containers, alignment libraries, NumPy, or external orchestration framework is needed.

| File | Responsibility |
|---|---|
| `prepare.py` | Generate and validate shared inputs, maps, neighborhoods, and semantic fixtures once. |
| `evaluate.py` | Typer commands, direct builds/subprocesses, output validation, check orchestration, scoring, bootstrap, fresh results. |
| `metrics.py` | Small pure Python functions for homologous anchors, interval union, aggregation, bootstrap, and fixture oracle. |
| `baseline_method/main.cpp` | Batched closed-syncmer selector and file I/O. |
| `baseline_method/sha256.h` | Readable standalone SHA-256 implementation; test against Python `hashlib`. No native code embedded in Python. |
| `baseline_method/implementation.json` | Build and execution argument arrays. |
| `baseline_method/config.json` | Fixed selected `s`; temporary values during the explicit tuning command only. |
| `new_algorithm/` | Initially an independent copy of the tuned baseline directory; freely editable and replaceable. |
| `tests/test_environment.py` | Focused standard-library `unittest` tests and temporary deliberately faulty selectors. |
| `README.md` | Setup, interface, commands, scientific interpretation, and explicit **minimize `combined_score`** instruction. |

Python suffices for preparation and linear scoring at this scale. The repeated neighborhood selection work belongs in the native algorithm files. No native preparation or scoring component is necessary. Keep functions small, document important interfaces, and explain coordinate maps, tie handling, boundary reconstruction, union coverage, and grouped resampling in comments/docstrings.

## One-time preparation

Run `uv run prepare.py`. Store all resources under `data/` next to the scripts. Accept `--data-dir PATH` for preparing another location. An existing complete preparation is validated and reused; incomplete preparation is an error with instructions to regenerate explicitly. `evaluate.py` never generates missing resources.

Generate in `(c, r, t)` order, using only `random.Random(seed).random()` for sampling, taking the first category whose cumulative probability strictly exceeds the draw:

- Compositions `c=0,1,2`, replicates `r=0..31`, reference length 4,096. Reference seed `100000 + 1000*c + r`.
- Balanced probabilities in A,C,G,T order: `(0.25,0.25,0.25,0.25)`; AT-rich: `(0.4,0.1,0.1,0.4)`.
- Repetitive: first base uniform; subsequently draw copy choice first, copy if draw `<0.7`, otherwise draw one uniform base. A replacement draw may equal the previous base.
- Independently generate each descendant with seed `200000 + 10000*c + 100*r + t`, rates `(0.01,0.03,0.05)`. At each reference base draw copy/substitution/deletion/copy-plus-insertion with probabilities `(1-e,0.8*e,0.1*e,0.1*e)`. Draw a base only when required; substitutions use A,C,G,T with the original removed. Store the copied/substituted base's descendant coordinate; deletion is `-1`; inserted bases have no ancestor.

Produce:

1. `manifest.json`: schema version, all fixed scientific parameters, seeds, ordering conventions, file names, sequence/pair/context counts, and generator Python version.
2. `sequences.txt`: 576 lines, one uppercase DNA sequence per line, alternating X,Y for each of 288 pairs. Repeat each reference for its three pairs, as specified in the experiment. No identifiers or homology information in algorithm inputs.
3. `pairs.json`: 288 objects containing `c,r,t`, X/Y line indices, and the 4,096-entry map `m`. Compute H from nonnegative entries; store lengths and H for validation, not as algorithm input.
4. `neighborhoods.txt` and `neighborhood_index.json`: iterate every complete start of every original input. Form its exact 61-symbol padded neighborhood using `#` outside the true sequence. Deduplicate exact strings in first-encounter order. Write each neighborhood with leading/trailing `#` removed as one DNA line. Store its center offset (20 minus the removed left padding), and, for each original sequence, an array mapping every start to a neighborhood line index. Thus each probe is an ordinary sequence with the same boundary pattern at its designated center. No `#` occurs inside a DNA input.
5. `fixtures.txt` and `fixtures.json`: short sequences, pair line indices, explicit maps, and fixed expected anchor sets for evaluator unit checks, as defined below.

Use Python dictionaries and streamed text writing; discard the deduplication dictionary after preparation. These are only a few million positions and roughly a hundred MB of neighborhood text, not a large sequence database. Persisting the index avoids rebuilding it on every evaluation. No candidate-specific reference answers are prepared.

Validate 96 distinct reference identities, 288 pairs, 32 pairs in each of nine cells, lengths, alphabet, map monotonicity/range, and map/event consistency. Validate every neighborhood mapping against the original sequence. Generate in a temporary directory and rename into place only after successful validation.

## Common algorithm interface

Each implementation directory supplies `implementation.json` with `build` (optional argument array) and `run` (required argument array). Expand only documented placeholders `{impl}`, `{build_dir}`, `{input}`, `{output}`, `{python}` to absolute paths; invoke with `subprocess.run`, without a shell. `{python}` denotes the evaluator's pinned interpreter. Run with the implementation directory as working directory. No build/run wrapper scripts are needed.

The supplied C++ manifest uses:

```
build: ["c++", "-O3", "-std=c++17", "-DNDEBUG", "{impl}/main.cpp", "-o", "{build_dir}/selector"]
run:   ["{build_dir}/selector", "--input", "{input}", "--output", "{output}", "--config", "{impl}/config.json"]
```

(The actual file is valid JSON.) A Python implementation can omit `build` and run `[{python}, {impl}/main.py, --input, {input}, --output, {output}]` with correctly quoted JSON strings. Dependencies/build configuration live in the implementation directory; the manifest can directly invoke that implementation's compiler or environment runner. No evaluator edits are required to replace an implementation.

Input is ASCII DNA, one nonempty sequence per LF-terminated line. Output is one LF-terminated line per input line containing zero or more space-separated nonnegative decimal start positions. An empty selection is a blank line, not an omitted record. Position order is immaterial. Reject missing/extra lines, malformed tokens, duplicates, and out-of-range starts; do not deduplicate invalid output silently. A sequence shorter than 21 must have an empty output. Equal words at different positions are distinct occurrences.

The selector processes the whole batch internally. Every line is a separate selection call with the same fixed selector parameters; other lines, their order, and previous calls must not affect it. All outputs, including neighborhood probes, are selected occurrence positions only. Algorithms never receive maps or compute metrics. Original and probe calls use exactly the same executable/configuration/interface. Boundary symbols are implicit outside each input string. Probe centers are evaluator metadata, not algorithm inputs.

## Baseline and initialization

Implement the exact closed-syncmer rule. For each s-mer compute SHA-256 of uppercase ASCII bases; compare the full 32-byte digest in big-endian byte order, then lexicographic s-mer string on a digest collision. Among equal minimum words choose the leftmost occurrence. A 21-mer is selected iff its minimum s-mer occurs at offset 0 or `21-s`.

Compute each sequence s-mer's digest once per call and reuse it across overlapping 21-mers. Scan at most 15 ranks per 21-mer; this small constant keeps the implementation simple. Equal ranks must not replace an earlier minimum. Do not canonicalize reverse complements or substitute a faster hash. Use `sha256.h` with standard fixed constants, tested against `hashlib.sha256` on all s-mers in the fixtures and known empty/`abc` vectors.

Add `uv run python evaluate.py tune-baseline baseline_method`. This evaluates exactly `s in {7,9,11,13,15,17,19}` using the same complete validation and score pipeline. Build once, run configurations sequentially, and save each result under `reports/baseline_s<S>.json`. Require every configuration to pass; otherwise repair the baseline before selecting. Choose the smallest mean L, breaking an exact float tie by smaller s. Write the winner into `baseline_method/config.json` and `reports/baseline_reference.json` (chosen s, full pair losses, checks, criteria, and input metadata). Finish by writing the winner's full result to root `results.json`; failure produces the usual invalid result.

Freeze this configuration for comparisons; ordinary `run` never tunes it. Copy the winning source, manifest, and config into `new_algorithm/` for the initial working implementation. This supplies one tuned prior algorithm, not seven competing baselines. Baseline comparison is optional diagnostic reporting and is never required to score a standalone implementation.

## Correctness and anti-gaming checks

Apply all checks to every baseline setting and candidate. Exact equality is required for integer counts, anchor sets, and selection sets; there are no statistical tolerances in checks.

**Occurrence validity.** Stream-parse all outputs from original, reversed, neighborhood, and fixture batches using the contract above. Extract words from inputs, never from algorithm claims. Pass only when every emitted record is valid. Reject duplicates even though they would not improve union coverage.

**Independent local selection.** Run the original 576-line batch, then the same batch reversed in a fresh process, then all distinct prepared neighborhoods in one further process. Compare reversed outputs after undoing line order; every set must be identical. For every original start, selected membership must equal membership of its designated center in its isolated neighborhood's output. Compare unselected as well as selected starts, and check all occurrences sharing a neighborhood. Check all true-end probes; clipped inputs reproduce their exact implicit boundary symbols. Do not sample neighborhoods or replace them with unrelated sequences. These are semantic checks on the experiment's own inputs; they cannot prove locality on all possible DNA strings.

**Anchor and coverage semantics.** Define `B = "ACGT" * 24` (length 96). Fixtures are: `(B,B)` with identity map; B with base 40 substituted A→C (identity map); B with G inserted immediately after base 40 (`m[i]=i` for `i<=40`, otherwise `i+1`); B with base 40 deleted (`m[40]=-1`, preceding positions unchanged, subsequent positions minus one); and `(W+"G"*21+W, W+"G"*21+W)` with identity map, where `W="ACGTTGCAACGTAGCTTACGA"`. The last fixture contains two identical 21-mer copies at starts 0 and 42, but cross-copy pairs are not homologous.

Run the algorithm on all fixture sequences in one batch. For each fixture, a deliberately simple independent oracle enumerates every selected `(i,j)` pair, checks all 21 characters and all 21 map correspondences, and marks each covered reference base in a Boolean array. Compare the entire anchor set and covered-base count with the production scorer. Empty selections may pass; no minimum coverage is imposed.

Also exercise the scorer with fixed selected sets in unit tests so empty or sparse algorithms cannot make oracle testing vacuous: all starts, overlapping starts 0 and 1 (22 covered bases on the identical pair), indel-crossing starts, and X start 0 versus Y start 42 in the repeat fixture (zero homologous anchors). Deliberately broken scorer variants ignoring homology, counting only string equality, or summing interval lengths must disagree with the oracle on these fixtures. These are correctness tests, not additional performance experiments.

## Scoring and uncertainty

For each original pair, construct selected-position membership sets. For each selected reference start i, let `j=m[i]`. Credit `(i,j)` iff j is a selected complete descendant start, the two 21-character slices are equal, and `m[i+a]==j+a` for every `a=0..20`. No other j can qualify; no all-versus-all matching is necessary. Sort credited reference starts and merge their length-21 intervals to obtain C. Set H to the count of nondeleted reference positions, including substituted positions and retained bases not coverable by any exact seed.

For each pair compute:

```
NX = len(X) - 20; NY = len(Y) - 20
coverage_fraction = C / H
uncovered_fraction = (H - C) / H
density = (nX + nY) / (NX + NY)
loss = uncovered_fraction + density
```

The sole primary metric is `mean_loss = math.fsum(pair_losses)/288`; valid `combined_score` is assigned this exact value, without transformation. **Minimize it.** Average pair ratios, not pooled counts. Each of the nine cells contains 32 equally weighted pairs. Use fixed coefficient 1 on density. This measures conserved homologous-base coverage at the specified occurrence-record cost: an extra percentage point of density must recover more than one percentage point of coverage. Union coverage prevents redundancy from earning repeated credit; both sequences' unmatched records cost density; H cannot be reduced to an easy region.

Report these diagnostics independently, never in the score:

- `mean_coverage_fraction`, `mean_uncovered_fraction`, `mean_seed_density`: arithmetic means of the corresponding pair ratios.
- `total_seed_records`, `total_homologous_bases`, `total_covered_bases`, `total_anchors`: sums over pairs (including repeated reference inputs).
- `pair_metrics`: c,r,t, NX,NY,nX,nY,H,C, anchor count and all four pair fractions/loss above.
- `cell_metrics`: the same means and totals for each composition/rate cell.
- `loss_ci95`: grouped percentile bootstrap interval for mean loss.
- `runtime_seconds`: wall time for the first original batch subprocess, including process startup and file I/O; `build_seconds`, `check_seconds`, `evaluation_seconds`: separately measured elapsed times. These are cost diagnostics, not claims about mapping runtime.

Bootstrap with `random.Random(300000)`: for each of 2,000 resamples, independently draw 32 replicate indices per composition using `int(random()*32)`, keeping all three descendants together. Average the resulting 288 losses. Sort estimates; use linear interpolation at index `(2000-1)*q`, q=0.025 and 0.975. The original mean, not the bootstrap mean, is the primary metric.

If a valid compatible `reports/baseline_reference.json` exists, report `baseline_s`, `candidate_minus_baseline_mean_loss`, `difference_ci95`, and Boolean `improvement_supported`. Use the same resampling indices on candidate-minus-baseline pair losses; support improvement only when the interval's upper endpoint is strictly below zero. Verify matching scientific parameters, sequences/maps and pair ordering directly before comparison; an incompatible/missing baseline makes comparison fields null, not the standalone score invalid. Never normalize by baseline performance.

## Evaluation lifecycle and results

Required CLI:

```
uv run python evaluate.py run new_algorithm
uv run python evaluate.py run baseline_method --data-dir /absolute/path/to/data
```

Resolve default data and root results paths relative to `evaluate.py`, not the working directory. Every command starts by atomically writing an invalid placeholder result, then removes previous intermediates under `.eval_work/`. Build into `.eval_work/build/` and store original/reversed/neighborhood/fixture output files separately there. Prepared data remain unchanged. Catch build errors, missing data, nonzero exits, timeouts, parse errors, check failures, and interruptions; atomically replace the root result on completion/failure with JSON using `allow_nan=False`. A hard termination may leave the fresh invalid placeholder, never a previous successful result.

Use the same local CPU machine, one process at a time, one thread, pinned Python environment, compiler and flags for supplied implementations. Record hardware/OS/compiler versions and effective build command. Set common numerical-library thread environment variables to 1. No warmup or repeated timing runs are needed because runtime is diagnostic. Build/setup time is excluded from algorithm runtime. Use a fixed 600-second limit per build or batch and 1 GiB output-file limit, checked while running/reading; terminate on excess. These generous operational limits are not optimization objectives. Do not skip expensive mandatory checks to publish a valid score.

Every result includes `correct`, `error`, `combined_score`, all metrics above, and separate Boolean-or-null fields `occurrence_valid`, `local_selection_valid`, `repeat_order_valid`, `anchor_coverage_valid`. Also include implementation/configuration and evaluation metadata. On success all mandatory checks are true and error is null. On failure use **`correct=false`, `combined_score=3.0`**: valid loss is in [0,2], so this finite sentinel is strictly noncompetitive for minimization. Preserve available diagnostic measurements, but use null for anything unavailable; never fabricate a primary metric equal to the penalty. An observed mean loss from a failed selector may be retained as diagnostic only. Unexecuted checks are null, not true. Missing or incomplete mandatory checks always invalidate the result.

## Build and verification sequence

1. **Smallest end-to-end path.** Implement preparation, manifests, baseline with provisional s=11, parser, production scorer, and Typer `run`. First use the identical fixture to test transport, then the full prepared experiment. Until all mandatory checks exist, results remain explicitly invalid with score 3. Verify an empty output line is distinct from a missing line; confirm no evaluator input contains partner/maps metadata.
2. **Preparation validation.** Run `uv run prepare.py` twice: second run reuses data. Generate independently into a temporary directory and compare resources directly byte-for-byte. Run generation/map/neighborhood unit tests, including substituted retained bases, inserted ancestry, deletions, and both sequence ends. Confirm expected pair/cell counts. No external download occurs.
3. **Native baseline validation.** Directly compile via the manifest, execute on fixtures, compare SHA-256 ranks with `hashlib`, and compare selections with a short Python oracle for every permitted s. Include homopolymers to verify leftmost repeated minima, and mock equal digests in the ranking unit test to exercise lexicographic collision handling. The Python oracle is a unit test, not another baseline. Verify no reverse-complement normalization.
4. **Complete checks and failure handling.** Implement full neighborhood/reversed-order checks and independent fixture oracle. Test deliberately faulty selectors that emit negative/out-of-range/duplicate starts, skip a line, select by `i % 2`, depend on batch order, or use sequence-global information. Each relevant check must fail; test a synthetic repeated neighborhood at shifted offsets to make the phase failure deterministic. Test the three faulty scorer variants described above. Empty/all-start selectors are test fixtures only: they pass valid semantics, with losses exactly 1 and at least 1 respectively. Test crash, build failure, missing data and shortened test timeout; each overwrites a preexisting success with fresh valid failure JSON and finite score 3.
5. **Metric validation.** Unit-test the plan's arithmetic examples: `(H,C,NX+NY,nX+nY)=(4000,3000,8000,1000)` gives 0.375; C=3200 gives 0.325; seed count=800 with C=3000 gives 0.350. Check mean-of-ratios versus pooled ratios using unequal denominators. Check union coverage, H including substitutions, all nine equal weights, loss bounds, and exact assignment `combined_score == mean_loss`. Hand-check bootstrap grouping/index reuse; identical candidate/baseline vectors give zero difference and interval, hence no supported improvement.
6. **Tune and initialize.** Run `uv run python evaluate.py tune-baseline baseline_method`; inspect all seven valid reports and verify the winner/tie rule. Copy the winning implementation into `new_algorithm`. Run both required CLI commands: selections, losses, check outcomes and bootstrap intervals must match exactly (timings may differ). Run from another working directory and with explicit `--data-dir`; root result placement and scientific metrics must remain identical.
7. **Repeated-discovery readiness.** Run `uv run python -m unittest discover -s tests`, then repeat both full evaluations. Confirm fresh intermediate files/results and deterministic scientific outputs. Record preparation/build/check/total timings in README; aim for a full evaluation within a few minutes on the documented workstation. If neighborhood processing dominates, optimize streaming and per-sequence s-mer rank reuse without sampling checks or changing inputs. State measured costs rather than claiming an unmeasured speed. README must explain commands, locality/boundaries, fixed loss and minimization direction, sentinel 3, baseline tuning, uncertainty and paired improvement evidence, and that the result concerns seed coverage at occurrence cost—not mapping accuracy or end-to-end speed.
