"""Tiered Harbor search with driver-owned state and independent Ray workers.

The search tries to maximize a benchmark's verified score. It alternates
between improving one implementation and starting fresh with what it learned.

    Campaign   Visit the configured tiers in order.
      Tier     Use one mix of agents and budgets until progress stalls.
        Race   Choose strategies, try them in parallel and rank submissions.
      Distill  Turn the accumulated evidence into guidance for a fresh start.

Open tasks.py to inspect the five builders and their inline instructions.

Start in search.py to see which results survive each transition. Follow
race.py into coordination.py for strategy selection and optimization.py
for the benchmark run. distillation.py uses the same auxiliary tasks as
planning to write AGENTS.md. Each agent invocation is a Harbor trial.

The driver owns the Archive. Ray workers receive compressed inputs, build
private tasks and return tar.gz bytes and metadata as separate results.
"""
