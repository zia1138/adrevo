"""Tiered Harbor search with driver-owned state and independent Ray workers.

A race compares strategies from a common workspace. Each tier names a
group of workers and specifies how to respond to progress or stagnation.
A transition chooses the next tier and can distill guidance, restart the
implementation, or do both. The global best survives every transition.

Start in search.py for tier transitions and race.py for stopping decisions.
coordination.py chooses between proposal.py, negotiation.py and portfolio.py.
optimization.py scores submissions and distillation.py produces AGENTS.md.
Each task module contains its builder, inline prompt, Ray worker and reader.
Each agent invocation is a Harbor trial.

The driver owns the Archive. Ray workers receive compressed inputs, build
private tasks and return tar.gz bytes and metadata as separate results.
"""
