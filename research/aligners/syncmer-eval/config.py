import textwrap

from adrevo.config import AdrevoConfig, AdrevoFile, ModelSpec
from pydantic_ai.models.openai import (
    OpenAIResponsesModel,
    OpenAIResponsesModelSettings,
)
from pydantic_ai.providers.openai import OpenAIProvider


SYSTEM_MSG = textwrap.dedent("""\
    Improve the Strobealign syncmer selector by replacing the complete
    `evo/src/seeding/syncmers.rs` module. Preserve its public Rust interface,
    canonical seed hashes and orientations, and reverse-complement symmetry.
    The file must remain a drop-in replacement for Strobealign.

    Maximize `combined_score`, the mean across benchmark cells of homologous
    exact k-mer coverage minus 0.5 times seed density. In each cell, coverage
    must stay within one percentage point of the starting baseline, and
    density must stay at or below 105% of baseline. Use the evaluator's
    per-cell diagnostics to check the effect of each change.
""")

STRATEGIES = (
    "Improve coverage of homologous regions at comparable seed density.",
    "Reduce redundant seeds while preserving coverage in repeat-rich alignments.",
    "Make one small change to seed selection and compare the per-cell diagnostics.",
    "Explore a different deterministic selection rule with the same public interface.",
)

# Reuse the local k-mer configuration's Flex token-cost assumptions.
MODEL_CONFIGS = (
    ("gpt-6.1-terra", 0.5, 2.5),
    ("gpt-6.1-sol", 1.0, 5.0),
    ("gpt-6-astra", 5.0, 25.0),
)


def build_evo_models() -> list[ModelSpec]:
    provider = OpenAIProvider()
    return [
        ModelSpec(
            model_id=f"{name}-{effort}",
            model=OpenAIResponsesModel(name, provider=provider),
            settings=OpenAIResponsesModelSettings(
                openai_reasoning_effort=effort,
                openai_service_tier="flex",
            ),
            input_token_cost=input_cost,
            output_token_cost=output_cost,
            max_concurrent_leases=4,
            max_model_turns=4,
        )
        for name, input_cost, output_cost in MODEL_CONFIGS
        for effort in ("medium", "high")
    ]


def get_adrevo_config() -> AdrevoConfig:
    return AdrevoConfig(
        build_evo_models=build_evo_models,
        task_sys_msg=SYSTEM_MSG,
        num_agent_workers=5,
        evaluate_file="evaluate.py",
        evo_dir="evo",
        evolvable_files=(AdrevoFile("evo/src/seeding/syncmers.rs", "rust"),),
        fixed_files=(
            AdrevoFile("evo/src/main.rs", "rust"),
            AdrevoFile("scoring.py", "python"),
        ),
        strategies=STRATEGIES,
        pr_no_strategy=0.2,
        pr_strategies=(0.35, 0.2, 0.15, 0.1),
        max_cost=5.0,
        # The evaluator gives Pixi 120 seconds and the batch runner 30 seconds.
        evaluator_timeout_sec=180,
        maximize_combined_score=True,
    )
