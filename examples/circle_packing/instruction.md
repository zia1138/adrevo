Maximize the sum of the radii of 26 non-overlapping circles contained in
the unit square. The verifier checks every boundary and pairwise distance.

Work in /app. Read AGENTS.md if present. You may add, remove and reorganize
files throughout this workspace, including helper modules and dependencies.
Keep main.py as the entry point and make the submission reproducible from
the source tree in a fresh directory.

Run `uv run python main.py` to write circle_packing.json with arrays named
centers (26 pairs) and radii (26 scalars). Run `uv run python evaluate.py`
to check the packing locally. Maximize combined_score with correct=true.
Keep dependencies and runtime small enough for the 45 second verification limit.
