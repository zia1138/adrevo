"""Run serverless Inkling 2 Small GRPO on the local Harbor tasks."""

import logging
import os
import subprocess
import sys
import tomllib
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from typing import Annotated

import tomli_w
import typer
from fireworks.training.sdk.tito._native_runtime import require_native
from training.examples.harbor_rl.harnesses.pi.prepare_tasks import prepare
from training.examples.harbor_rl.harnesses.pi.rollout import make_rollout_fn
from training.examples.harbor_rl.tito.rollout import HarborSettings
from training.examples.harbor_rl.tito.sidecar import TITOSidecarSettings
from training.examples.harbor_rl.tito.trial import load_harbor_rows
from training.recipes.experiment.async_rl_loop_serverless import Config, main as train
from training.renderer.tito import get_tito_renderer_certification
from training.utils.tokenizers import load_tokenizer

from inkling_tito import RENDERER, REVISION, TOKENIZER, register

MODEL = "accounts/fireworks/models/inkling-2-small"


def main(
    tasks: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="Directory of Harbor tasks")
    ] = Path("./tasks"),
) -> None:
    """Train Inkling 2 Small on every Harbor task in the directory."""
    if not os.environ.get("FIREWORKS_API_KEY"):
        raise typer.UsageError("Set FIREWORKS_API_KEY before training")
    if sys.platform != "linux":
        raise typer.UsageError("Run on a Linux x86-64 Docker host with the native Fireworks TITO wheel")
    require_native()

    logging.basicConfig(level=logging.INFO)
    for handler in logging.getLogger().handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.INFO)
    register()
    tokenizer = load_tokenizer(TOKENIZER, REVISION, base_model=MODEL)
    get_tito_renderer_certification(RENDERER, tokenizer)

    run_dir = Path(mkdtemp(prefix="pi-inkling-rl-", dir=Path.cwd()))
    prepared_root = run_dir / "prepared"
    for index, task in enumerate(prepare(tasks, prepared_root)):
        image = f"pi-harbor-agent:{run_dir.name}-{index}"
        subprocess.run(
            ["docker", "build", "--load", "--tag", image, str(task / "environment")],
            check=True,
        )
        config_path = task / "task.toml"
        task_config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        task_config.setdefault("environment", {})["docker_image"] = image
        config_path.write_text(tomli_w.dumps(task_config), encoding="utf-8")

    harbor = HarborSettings(
        tito=TITOSidecarSettings(RENDERER, run_dir / "sidecar"),
        trials_dir=run_dir / "trials",
        tool_timeout_seconds=30,
    )
    config = Config(
        base_model=MODEL,
        tokenizer_model=TOKENIZER,
        tokenizer_revision=REVISION,
        training_tier="free",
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
    rows = load_harbor_rows(prepared_root)
    typer.echo(f"Training on {len(rows)} Harbor tasks. Run directory: {run_dir}")
    typer.echo(train(config, rows=rows, rollout_fn_factory=partial(make_rollout_fn, harbor=harbor)))


if __name__ == "__main__":
    typer.run(main)
