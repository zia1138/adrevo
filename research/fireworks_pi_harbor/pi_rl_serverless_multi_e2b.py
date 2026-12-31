"""Train a DeepSeek 1017 LoRA with Pi rollouts and Harbor grading on E2B.

On a Linux amd64 Docker builder, set E2B_API_KEY and prepare the dataset once:
    uv run pi_rl_serverless_multi_e2b.py prepare ./tasks ./e2b-bundle

Copy e2b-bundle to the training machine if needed. Set E2B_API_KEY for the
same E2B team and FIREWORKS_API_KEY. The train command runs without Docker:
    uv run pi_rl_serverless_multi_e2b.py train ./e2b-bundle
"""

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
import tomllib
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import tomli_w
from harbor.models.task.config import TaskConfig, VerifierEnvironmentMode
from harbor.models.task.verifier_mode import resolve_task_verifier_mode
from training.examples.harbor_rl.harnesses.pi.prepare_tasks import prepare
from training.examples.harbor_rl.harnesses.pi.rollout import make_rollout_fn
from training.examples.harbor_rl.sandboxes.e2b.templates import (
    load_e2b_manifest,
    prebuild_e2b_templates,
    verify_e2b_task,
)
from training.examples.harbor_rl.tito.rollout import HarborSettings
from training.examples.harbor_rl.tito.sidecar import TITOSidecarSettings
from training.examples.harbor_rl.tito.trial import load_harbor_rows, task_name_from_row
from training.recipes.experiment.async_rl_loop_serverless import Config, main as train


def pin_verifier_base(dockerfile: Path) -> None:
    """Pin the separate verifier's base image in the prepared copy."""
    if not dockerfile.is_file() or dockerfile.is_symlink() or dockerfile.parent.is_symlink():
        raise ValueError(f"{dockerfile} must be a regular file in the verifier build context")
    source = dockerfile.read_text(encoding="utf-8")
    base = re.search(r"^[ \t]*FROM[ \t]+([^\s]+)", source, re.IGNORECASE | re.MULTILINE)
    if base is None or base[1].startswith(("--", "$")):
        raise ValueError(f"{dockerfile} needs a literal, digest-pinned FROM image")
    if "@sha256:" in base[1]:
        return

    manifest = subprocess.check_output(
        ["docker", "buildx", "imagetools", "inspect", "--format", "{{json .Manifest}}", "--", base[1]],
        text=True,
    )
    digest = json.loads(manifest)["digest"]
    pinned = f"{base[1]}@{digest}"
    patched = source[:base.start(1)] + pinned + source[base.end(1):]
    dockerfile.write_text(patched, encoding="utf-8")


def prepare_bundle(dataset: Path, bundle: Path) -> None:
    # E2B's template builder archives Linux amd64 task and TITO images.
    os.environ["DOCKER_DEFAULT_PLATFORM"] = "linux/amd64"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pi-e2b-", dir=bundle.parent) as directory:
        staging = Path(directory) / "bundle"
        task_root = staging / "tasks"
        for index, task in enumerate(prepare(dataset, task_root)):
            task_toml = task / "task.toml"
            settings = tomllib.loads(task_toml.read_text(encoding="utf-8"))
            verifier_mode = resolve_task_verifier_mode(TaskConfig.model_validate(settings))
            if verifier_mode == VerifierEnvironmentMode.SEPARATE:
                pin_verifier_base(task / "tests" / "Dockerfile")

            image = f"pi-harbor-e2b:{Path(directory).name}-{index}"
            subprocess.run(
                ["docker", "build", "--load", "--tag", image, str(task / "environment")],
                check=True,
            )
            image_id = subprocess.check_output(
                ["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True
            ).strip()
            settings.setdefault("environment", {})["docker_image"] = image_id
            task_toml.write_text(tomli_w.dumps(settings), encoding="utf-8")

        rows = load_harbor_rows(task_root)
        asyncio.run(prebuild_e2b_templates(rows, trials_dir=staging))
        staging.rename(bundle)
    print(f"Prepared E2B bundle at {bundle}")


def train_bundle(bundle: Path) -> None:
    manifest_path = bundle / "e2b-templates.json"
    templates = load_e2b_manifest(manifest_path)
    task_root = bundle / "tasks"
    rows = load_harbor_rows(task_root)
    for row in rows:
        name = task_name_from_row(row)
        if name not in templates:
            raise ValueError(f"E2B template manifest has no entry for {name}")
        verify_e2b_task(templates[name], task_root / name)

    run_dir = Path(mkdtemp(prefix="pi-rl-e2b-", dir=Path.cwd()))
    harbor = HarborSettings(
        tito=TITOSidecarSettings("deepseek_v41_flash", run_dir / "sidecar"),
        environment="e2b",
        e2b_template_manifest=manifest_path,
        trials_dir=run_dir / "trials",
        max_concurrent_trials=4,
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
        prompt_groups_per_step=2,
        shuffle=True,
        max_seq_len=16384,
        max_completion_tokens=4096,
        log_path=str(run_dir),
    )
    result = train(config, rows=rows, rollout_fn_factory=partial(make_rollout_fn, harbor=harbor))
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="Build task images and publish E2B templates")
    prepare_parser.add_argument("dataset", type=Path, help="Directory of Harbor tasks")
    prepare_parser.add_argument("bundle", type=Path, help="New output directory for the bundle")
    train_parser = commands.add_parser("train", help="Run serverless GRPO using a prepared E2B bundle")
    train_parser.add_argument("bundle", type=Path, help="Directory created by prepare")
    args = parser.parse_args()
    bundle = args.bundle.expanduser().resolve()
    if not os.environ.get("E2B_API_KEY"):
        parser.error("Set E2B_API_KEY")

    logging.basicConfig(level=logging.INFO)
    for handler in logging.getLogger().handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.INFO)

    if args.command == "prepare":
        dataset = args.dataset.expanduser().resolve()
        if not dataset.is_dir():
            prepare_parser.error(f"{dataset} must be a directory")
        if bundle.exists() or bundle.is_relative_to(dataset):
            prepare_parser.error("Choose a new bundle directory outside the dataset")
        prepare_bundle(dataset, bundle)
    else:
        if not os.environ.get("FIREWORKS_API_KEY"):
            train_parser.error("Set FIREWORKS_API_KEY before training")
        if not (bundle / "e2b-templates.json").is_file() or not (bundle / "tasks").is_dir():
            train_parser.error(f"{bundle} must contain e2b-templates.json and tasks/")
        train_bundle(bundle)


if __name__ == "__main__":
    main()
