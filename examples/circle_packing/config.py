from adrevo.config import AdrevoConfig, JobSpec


def get_adrevo_config() -> AdrevoConfig:
    """Share ten parent claims across five workers after scoring the seed.

    Each claim has a 40% chance of trying a new layout, a 40% chance of
    refining the current layout and a 20% chance of receiving no hint.
    If a claim tries several jobs, each sees the same hint and parent score.
    """
    return AdrevoConfig(
        # Try Pi with a short budget, then a longer one, then other agents.
        # Each file runs independently with harbor run -c <filename>.
        # Remove ranks for providers you don't have credentials for.
        job_ladder=(
            JobSpec("job.yaml", max_concurrent_leases=5),
            JobSpec("job-pi-long.yaml", max_concurrent_leases=3),
            JobSpec("job-codex.yaml", max_concurrent_leases=2),
            JobSpec("job-claude.yaml", max_concurrent_leases=1),
        ),
        num_agent_workers=5,
        max_generations=10,
        maximize_combined_score=True,
        backtrack_steps=1,
        strategies=(
            "Try a different initial arrangement of circle centers.",
            "Refine the current arrangement using constrained local optimization.",
        ),
        pr_strategies=(0.4, 0.4),
        pr_no_strategy=0.2,
    )
