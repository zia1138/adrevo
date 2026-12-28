# Circle packing

## Objective

Maximize the sum of the radii of 26 non-overlapping circles inside the unit
square. A higher `combined_score` is better only when `correct` is true.

## Constraints and submission

- Keep each circle entirely inside the square. The distance between any two
  centers must be at least the sum of their radii.
- Use finite coordinates and finite, nonnegative radii.
- Keep the solution in `main.py`. Aim for a runtime under 30 seconds.
  The program must finish within 2 minutes.
- Running `main.py` must write `circle_packing.json` with `centers` as 26
  pairs of coordinates and `radii` as 26 corresponding numbers.
- The verifier reruns the submitted source. Make results reproducible and
  leave the best valid implementation in `main.py`.
- Use fixed random seeds if employing stochastic methods for reproducibility.

## Local evaluation

To measure the baseline or a change, run both commands in the application
directory. The first generates the packing. The second scores the JSON already
on disk, so running it alone can report a stale result.

```bash
uv run python main.py
uv run python evaluate.py
```

Inspect `results.json` for `correct`, `combined_score` and any `error`. Keep
the evaluator unchanged.

## Limit Experiment Time

To ensure an experiment ends within a reasonable time frame, kill the run if it exceeds
45 seconds.

## Stopping criterion

Before editing `main.py`, run both evaluation commands and record the starting
`combined_score` from `results.json`. Keep this baseline fixed for the trial.
After each change, rerun both commands. As soon as `correct` is true and
`combined_score` strictly exceeds the baseline, leave that version in
`main.py` and stop. Do not run further experiments.
