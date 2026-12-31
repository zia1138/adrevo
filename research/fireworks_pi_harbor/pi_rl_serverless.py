"""Train a DeepSeek 1017 LoRA with Pi, Harbor, and Fireworks Serverless GRPO.

Start Docker and set FIREWORKS_API_KEY. For the bundled task, run:
    uv run pi_rl_serverless.py tasks/log-level-counts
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
    parser.add_argument("task", type=Path, help="Local Harbor task directory")
    task = parser.parse_args().task.expanduser()
    if not (task / "task.toml").is_file():
        parser.error(f"{task} must contain task.toml")
    if not os.environ.get("FIREWORKS_API_KEY"):
        parser.error("Set FIREWORKS_API_KEY before training")

    logging.basicConfig(level=logging.INFO)
    for handler in logging.getLogger().handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.INFO)       
    run_dir = Path(mkdtemp(prefix="pi-rl-", dir=Path.cwd()))
    (prepared_task,) = prepare(task, run_dir / "prepared")

    # Install Pi at image build time so the trials can reuse the local image.
    image = f"pi-harbor-agent:{run_dir.name}"
    subprocess.run(
        ["docker", "build", "--load", "--tag", image, str(prepared_task / "environment")],
        check=True,
    )
    task_toml = prepared_task / "task.toml"
    task_config = tomllib.loads(task_toml.read_text(encoding="utf-8"))
    task_config.setdefault("environment", {})["docker_image"] = image
    task_toml.write_text(tomli_w.dumps(task_config), encoding="utf-8")

    # The Pi harness sends model calls through TITO and returns the Harbor reward.
    harbor = HarborSettings(
        tito=TITOSidecarSettings("deepseek_v41_flash", run_dir / "sidecar"),
        trials_dir=run_dir / "trials",
        tool_timeout_seconds=30,
    )
    config = Config(
        base_model="accounts/fireworks/models/deepseek-v4p1-flash-1017",
        tokenizer_model="deepseek-ai/DeepSeek-V4.1-Flash",
        tokenizer_revision="2cba9e42aa026125f3ed06c6d98c1db82f7ca027",
        lora_rank=16,
        completions_per_prompt=4,
        min_group_size=2,
        max_incomplete_group_retries=0,
        prompt_groups_per_step=1,
        max_seq_len=16384,
        max_completion_tokens=4096,
        log_path=str(run_dir),
    )
    result = train(
        config,
        rows=load_harbor_rows(prepared_task),
        rollout_fn_factory=partial(make_rollout_fn, harbor=harbor),
    )
    print(result)


if __name__ == "__main__":
    main()
