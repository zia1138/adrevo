"""Train a DeepSeek 1017 LoRA with Pi on a local Harbor dataset.

Start Docker, set FIREWORKS_API_KEY, and build any separate verifier images.
Run `uv run pi_rl_serverless_multi.py ./tasks`, with one subdirectory per task.
"""

import argparse
import logging
import os
import subprocess
import tomllib
from functools import partial
from pathlib import Path
from tempfile import mkdtemp

import tomli_w
from training.examples.harbor_rl.harnesses.pi.prepare_tasks import prepare
from training.examples.harbor_rl.harnesses.pi.rollout import make_rollout_fn
from training.examples.harbor_rl.tito.rollout import HarborSettings
from training.examples.harbor_rl.tito.sidecar import TITOSidecarSettings
from training.examples.harbor_rl.tito.trial import load_harbor_rows
from training.recipes.experiment.async_rl_loop_serverless import Config, main as train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="Directory containing Harbor task folders")
    dataset = parser.parse_args().dataset.expanduser()
    if not dataset.is_dir():
        parser.error(f"{dataset} must be a directory")
    if not os.environ.get("FIREWORKS_API_KEY"):
        parser.error("Set FIREWORKS_API_KEY before training")

    logging.basicConfig(level=logging.INFO)
    for handler in logging.getLogger().handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.INFO)    
    run_dir = Path(mkdtemp(prefix="pi-rl-multi-", dir=Path.cwd()))
    prepared_root = run_dir / "prepared"
    prepared_tasks = prepare(dataset, prepared_root)

    # Build each task's Pi image before Harbor starts its isolated trials.
    for index, task in enumerate(prepared_tasks):
        image = f"pi-harbor-agent:{run_dir.name}-{index}"
        subprocess.run(
            ["docker", "build", "--load", "--tag", image, str(task / "environment")],
            check=True,
        )
        task_toml = task / "task.toml"
        task_config = tomllib.loads(task_toml.read_text(encoding="utf-8"))
        task_config.setdefault("environment", {})["docker_image"] = image
        task_toml.write_text(tomli_w.dumps(task_config), encoding="utf-8")

    harbor = HarborSettings(
        tito=TITOSidecarSettings("deepseek_v41_flash", run_dir / "sidecar"),
        trials_dir=run_dir / "trials",
        tool_timeout_seconds=30,
    )
    config = Config(
        base_model="accounts/fireworks/models/deepseek-v4p1-flash-1017",
        tokenizer_model="deepseek-ai/DeepSeek-V4.1-Flash",
        tokenizer_revision="2cba9e42aa026125f3ed06c6d98c1db82f7ca027",
        epochs=1,
        shuffle=True,
        seed=0,
        prompt_groups_per_step=1,
        completions_per_prompt=8,
        min_group_size=4,
        max_incomplete_group_retries=1,
        max_concurrency_rollout_sample=8,
        sampling_steps_ahead=0,
        temperature=1.0,
        learning_rate=3e-5,
        lora_rank=16,
        max_seq_len=16384,
        max_completion_tokens=4096,
        log_path=str(run_dir),
    )
    result = train(
        config,
        rows=load_harbor_rows(prepared_root),
        rollout_fn_factory=partial(make_rollout_fn, harbor=harbor),
    )
    print(result)


if __name__ == "__main__":
    main()
