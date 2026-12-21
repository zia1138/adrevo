Improve the existing solution in `/app/main.py` so it achieves a strictly
higher `combined_score` (the sum of the radii of 26 non-overlapping circles
contained in the unit square) with `correct=true`, then stop. The verifier
checks every boundary and pairwise distance.

Work in `/app`. Run `uv run python evaluate.py` first to see the current
baseline `combined_score`.

Rules:
1. **Always write your changes to `/app/main.py`.** Do not put your solution in
   any other file.
2. **Make `/app/main.py` efficient.** It must run within 30 seconds if possible.
3. **Evaluate after each change** by running `uv run python evaluate.py` in
   `/app`.
4. **Stop immediately once you find a better solution:** as soon as
   `uv run python evaluate.py` reports `correct=true` and a `combined_score`
   strictly higher than the baseline, ensure that solution is saved in
   `/app/main.py` and stop—do not continue optimizing further.
