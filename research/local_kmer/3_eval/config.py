import textwrap
from pathlib import Path

from adrevo.config import AdrevoConfig, AdrevoFile, ModelSpec
from pydantic_ai.models.openai import (
    OpenAIResponsesModel,
    OpenAIResponsesModelSettings,
)
from pydantic_ai.providers.openai import OpenAIProvider


PROJECT_DIR = Path(__file__).resolve().parent


SYSTEM_MSG = textwrap.dedent("""\
    Improve the local 21-mer selector in `new_algorithm/` to minimize
    `combined_score`, which is the mean loss from uncovered homologous bases
    plus selected-seed density.

    Edit only the configured candidate files. Preserve the evaluator's command
    and output interface. Selection must be deterministic, bounded, and depend
    only on each supplied local neighborhood. Read the evaluator and fixed files
    for the complete scoring and validity requirements.
""")


strategies = (
    "Design a deterministic bounded local selector with lower uncovered-homology loss plus seed-density cost.",
    "Improve the closed-syncmer ranking, tie handling, endpoint choices, or selection structure while preserving determinism and locality.",
    "Make a small, interpretable change and use the coverage and density diagnostics to understand whether it lowers loss.",
    "Use the permitted local neighborhood or complementary local features when their added coverage justifies their seed cost.",
)

pr_no_strategy = 0.2
pr_strategies = (0.35, 0.2, 0.15, 0.1)


# Flex/Batch prices per 1M tokens. Each model is used at medium, then high effort.
MODEL_CONFIGS = (
    {
        "name": "gpt-6.1-terra",
        "input_token_cost": 0.5,
        "output_token_cost": 2.5,
        "max_concurrent_leases": 4,
        "max_model_turns": 4,
    },
    {
        "name": "gpt-6.1-sol",
        "input_token_cost": 1.0,
        "output_token_cost": 5.0,
        "max_concurrent_leases": 4,
        "max_model_turns": 4,
    },
    {
        "name": "gpt-6-astra",
        "input_token_cost": 5.0,
        "output_token_cost": 25.0,
        "max_concurrent_leases": 4,
        "max_model_turns": 4,
    },
)


def build_evo_models() -> list[ModelSpec]:
    openai_provider = OpenAIProvider()
    return [
        ModelSpec(
            model_id=f"{model_config['name']}-{reasoning_effort}",
            model=OpenAIResponsesModel(
                model_config["name"], provider=openai_provider
            ),
            settings=OpenAIResponsesModelSettings(
                openai_reasoning_effort=reasoning_effort,
                openai_service_tier="flex",
            ),
            input_token_cost=model_config["input_token_cost"],
            output_token_cost=model_config["output_token_cost"],
            max_concurrent_leases=model_config["max_concurrent_leases"],
            max_model_turns=model_config["max_model_turns"],
        )
        for model_config in MODEL_CONFIGS
        for reasoning_effort in ("medium", "high")
    ]


def get_adrevo_config() -> AdrevoConfig:
    return AdrevoConfig(
        num_agent_workers=5,
        task_sys_msg=SYSTEM_MSG,
        build_evo_models=build_evo_models,
        evolvable_files=(
            AdrevoFile(file="new_algorithm/main.cpp", lang_identifier="cpp"),
        ),
        fixed_files=(
            AdrevoFile(file="new_algorithm/config.json", lang_identifier="json"),
            AdrevoFile(file="new_algorithm/implementation.json", lang_identifier="json"),
            AdrevoFile(file="new_algorithm/sha256.h", lang_identifier="cpp"),
            AdrevoFile(file="metrics.py", lang_identifier="python"),
        ),
        evaluate_file="evaluate.py",
        evo_dir="new_algorithm",
        project_archive_exclude_dirs=("data", ".eval_work", ".venv", ".uv-cache"),
        evaluator_args=("--data-dir", str(PROJECT_DIR / "data")),
        model_wait_poll_sec=2.0,
        strategies=strategies,
        pr_no_strategy=pr_no_strategy,
        pr_strategies=pr_strategies,
        max_cost=5.0,
        evaluator_timeout_sec=660,
        maximize_combined_score=False,
    )
