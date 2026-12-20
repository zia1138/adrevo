Maximize the sum of the radii of 26 non-overlapping circles contained in
the unit square. The verifier checks every boundary and pairwise distance.

Work in `/app`. You can run `uv run python evaluate.py` to check the packing
locally.

Requirements:
- Your solution must be in `/app/main.py` (do not put the final solution in a
  different file).
- At each iteration, write your improved packing to `/app/main.py` and verify
  with `uv run python evaluate.py` that `combined_score` improved with
  `correct=true`.
- Your solution must be efficient and run within 30 seconds if possible.
- Stop as soon as `/app/main.py` achieves an improved `combined_score` with
  `correct=true`.
