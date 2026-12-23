# Circle packing

## Objective

Maximize the sum of the radii of 26 non-overlapping circles inside the unit
square. A higher `combined_score` is better only when `correct` is true.

## Constraints and submission

- Keep each circle entirely inside the square. The distance between any two
  centers must be at least the sum of their radii.
- Use finite coordinates and finite, nonnegative radii.
- Keep the solution in `main.py`. Aim for a runtime under 30 seconds.
- Running `main.py` must write `circle_packing.json` with `centers` as 26
  pairs of coordinates and `radii` as 26 corresponding numbers.
- The verifier reruns the submitted source. Make results reproducible and
  leave the best valid implementation in `main.py`.

## Local evaluation

To measure the baseline or a change, run both commands in the workspace
directory. The first generates the packing. The second scores the JSON already
on disk, so running it alone can report a stale result.

```bash
uv run python main.py
uv run python evaluate.py
```

Inspect `results.json` for `correct`, `combined_score` and any `error`. Keep
the evaluator unchanged.

## Stopping criterion

Before editing `main.py`, run both evaluation commands and record the starting
`combined_score` from `results.json`. Keep this baseline fixed for the trial.
After each change, rerun both commands. As soon as `correct` is true and
`combined_score` strictly exceeds the baseline, leave that version in
`main.py` and stop. Do not run further experiments.

## Research notes

The best known result for the sum of radii when packing 26 circles in a unit square is 2.635.

Key insights to explore:
1. The optimal arrangement likely involves variable-sized circles
2. A pure hexagonal arrangement may not be optimal due to edge effects
3. The densest known circle packings often use a hybrid approach
4. The optimization routine is critically important - simple physics-based models with carefully tuned parameters
5. Consider strategic placement of circles at square corners and edges
6. Adjusting the pattern to place larger circles at the center and smaller at the edges
7. The math literature suggests special arrangements for specific values of n
8. You can use the scipy optimize package (e.g. LP or SLSQP) to optimize the radii given center locations and constraints
9. Computational efficiency is also important. The program must run within 2 minutes.

The best known result is a research reference. Any valid improvement over
the trial baseline meets the stopping criterion.

Determinism: Use fixed random seeds if employing stochastic methods for reproducibility.
