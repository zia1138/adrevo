# Standalone syncmer evaluator

Create a standalone project in `research/aligners/syncmer-eval/`. Run it with `uv run python evaluate.py run`. Each scoring run rebuilds the Rust harness with Pixi, evaluates the candidate syncmer module, and writes a fresh `results.json` beside `evaluate.py`. The candidate is a complete drop-in replacement for Strobealign's `src/seeding/syncmers.rs`.

## Project files

| Path | Purpose |
| --- | --- |
| `evaluate.py`, `pyproject.toml`, `uv.lock` | Evaluator CLI and its own uv environment. Use the Python standard library for subprocesses, argument parsing, and scoring. |
| `pixi.toml`, `pixi.lock` | Project-local Rust environment, pinned to Strobealign's Rust 1.97.0. |
| `evo/src/seeding/syncmers.rs` | Complete candidate module. Initialize it byte-for-byte from Strobealign at `ed5f3b4`. |
| `evo/src/main.rs`, `evo/src/packed_seq.rs`, `evo/src/seeding/{mod,hash}.rs` | Fixed Rust harness, with copies of the upstream packed sequence and hash helpers. Mirror the upstream `InvalidSeedingParameter` variants and error messages in the harness. |
| `benchmark/` | Prepared alignments, exact-match runs, and frozen upstream baseline counts. |

Resolve project files relative to `evaluate.py`. The optional argument in `evaluate.py run evo` names the project-relative harness source directory and defaults to `evo`. Both invocations use the same source file and write the same result. The checkout, environment manifests, and benchmark files are sufficient to run the project on a platform covered by the Pixi manifest with Pixi and uv installed.

## Build and run

1. At the start of `run`, atomically write an invalid placeholder to `results.json`.
2. Create a fresh working directory under `.build/` for this run. Invoke the following command with absolute paths and bounded build time. Compiling `main.rs` resolves `seeding::syncmers` to the current candidate module in that source tree.

   ```bash
   pixi run --manifest-path "$project/pixi.toml" --locked --executable rustc \
     --edition=2024 -O "$source/src/main.rs" -o "$work/seedbench"
   ```

3. Run the newly built executable once with a bounded timeout. Run the compatibility probes and collect selections for all 144 benchmark pairs in that invocation. Use independent, shuffled TSV records with opaque IDs, a representation flag (`packed` for the reference or `ascii` for the mutant), and the ungapped sequence. Use `k=20, s=16, t=3` for scoring. Return one row per ID with a comma-separated list of selected starts, with an empty list when no starts are selected.
4. Validate the batch and compute the score in Python. Replace the placeholder atomically using a temporary file in the result directory and strict JSON serialization. A hard interruption may leave the placeholder or that run's final result.

## Strobealign compatibility

- Keep the public types, method signatures, and trait implementations from the upstream module. The fixed harness calls `SyncmerIterator::new(seq, k, s, t)` through a generic `S: SeqAccess` function and exercises `&[u8]`, `&PackedSeq`, and `&PackedSeqSlice<'_>`. Keep `SyncmerParameters::try_new(k, s)`, its validation, and public `k`, `s`, and `t` fields.
- The iterator yields `Syncmer` records with unique, ascending, zero-based positions relative to the supplied sequence or slice. For each selected k-mer, verify `hash()` and `is_forward()` against the upstream canonical encoding and hash. Verify that `toggle_orientation()` flips the orientation and preserves the hash. The candidate decides which valid k-mers to select.
- Probe sequences shorter than `k`, ambiguous ASCII bases, equivalent ASCII and packed ACGT input, and packed slices with a nonzero offset. Verify reverse-complement selection and hashes using the mirrored coordinate `n - k - position`. Strobealign depends on this symmetry to reuse the selected candidates for the reverse query. Python also verifies batch IDs, ordering, uniqueness, and bounds.
- As a release check, build Strobealign with the candidate file substituted into a scratch checkout using its normal Pixi build. Use this check when setting up the harness and again before accepting a candidate as a drop-in replacement.

## Prepare inputs once

Run `uv run python evaluate.py prepare` once with the upstream module to freeze a deterministic benchmark and its per-cell baseline counts. Scoring reads these files and reports an error if they are missing or invalid. Use `uv run python evaluate.py inspect --case ID --start 0 --width 100` to view a prepared alignment.

Generate 16 pairs per cell, each with a 10 kb reference. Cross three repeat fractions (0%, 20%, 50%) with three edit profiles (identity, mixed and high mixed). For repeat-rich references, replace that fraction of 100-base blocks with copies of a small set of random and tandem-repeat templates. For mixed and high mixed, use substitution/insertion/deletion probabilities of 1%/0.2%/0.2% and 4%/1%/1%, respectively. Draw indel lengths uniformly from 1–3 bases.

Start with identical copies and emit both alignment rows as edits are applied. A substitution emits two different bases in the same column. An insertion emits a mutant base opposite a reference gap, and a deletion emits a reference base opposite a mutant gap. Both rows have the same alignment length, and every column has at least one base. Save both rows for `inspect --case ID --start 0 --width 100` and strip gaps before passing the sequences to Rust.

### Match homologous k-mers in alignment coordinates

Number ungapped offsets and alignment columns independently, starting at zero. Scanning each gapped row left to right maps every ungapped offset to the column where its base appears. A selected reference start and mutant start form a homologous exact match when each of their `k` bases occupies the same consecutive alignment columns and the two rows agree at every column. A gap or substitution within the span breaks the match. Identical k-mers at different repeat copies occupy different columns and receive no coverage for that pairing.

```text
column      01234567
reference   ACG-TACA
mutant      ACGGTACA
```

With `k=3`, selected starts `[0,3,4]` in the reference and `[0,4,5]` in the mutant match across columns `[0,3)`, `[4,7)` and `[5,8)`. For example, reference offset 3 and mutant offset 4 both start at column 4, immediately after the insertion. A seed at reference offset 2 would jump from column 2 to column 4 and fail the consecutive-column check. The matched seeds cover seven distinct columns, so coverage is `7/8`, with the gap column included in the denominator. Density is `6/11` because there are six selected starts out of eleven possible starts across the two ungapped sequences.

For fast evaluation, compute maximal exact, gap-free runs once during `prepare` and store each as `(ref_start, mutant_start, alignment_start, length)`. Inside a run, equal offsets from its two sequence starts identify the same alignment column. A match at offset `i` requires `i + k <= length`. Merge the emitted coverage intervals before counting columns. Use the original upstream module to generate the baseline counts.

## Score and result contract

- **Coverage `C`** is the number of distinct columns covered by homologous exact matches divided by the total alignment length, including gap and mismatch columns.
- **Density `D`** is the number of selected starts across both sequences divided by the total possible starts, using `max(0, n - k + 1)` per sequence.
- Pool the numerators and denominators within each cell, and give the nine cells equal weight. **Maximize `combined_score = mean(C - 0.5 * D)`**. A valid candidate may lose at most 1 percentage point of baseline coverage and may reach at most 105% of baseline density in each cell.

Every completed scoring attempt writes a root-level JSON object with these fields.

| Outcome | `correct` | `error` | `combined_score` |
| --- | --- | --- | --- |
| All checks and baseline gates pass | `true` | `null` | Finite numeric score |
| Build, input, timeout, runner, validation, or baseline gate failure | `false` | Actionable message | `-1.0` |

Include per-cell coverage and density and build and selection times when available. Use the same failure contract for the initial placeholder so a failed rebuild cannot leave a previous successful score behind.

## Acceptance

- Run the upstream module and verify that the measured baseline counts match the frozen baseline. Check that `run` and `run evo` produce the same score, including when launched from a different working directory.
- Break a public signature in a test copy and verify that the rebuild fails and writes the failure result. Run a compatible replacement with visibly different seed output and confirm that the fresh executable uses it. Check its drop-in compatibility with a Strobealign build.
- Test the worked insertion example, the swapped-row deletion example, a substitution inside a seed, and a repeated k-mer selected at a different locus. Verify that the run-based coverage calculation agrees with direct alignment-column projection on those fixtures.
