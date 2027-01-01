"""Clone strobealign-evaluation into read_sim/ before building the Modal image.

From read_sim/, clone the repository once (skip if already present):

    git clone https://github.com/NBISweden/strobealign-evaluation.git

Then build and publish the image:

    uv run --locked python build_image.py

This script bakes two local inputs into /workspace/strobealign-evaluation/
inside the image:

    read_sim/strobealign-evaluation/   Workflow source, including the Snakefile
    read_sim/pixi.toml                 Dependencies to install alongside it

Modal runs "pixi install" in that directory and publishes the image as
strobealign-eval-runtime. simulate_reads.py runs the workflow from that
snapshot. Rebuild after pulling upstream changes or editing either input.
"""

import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import modal


IMAGE_NAME = "strobealign-eval-runtime"
WORKSPACE = "/workspace/strobealign-evaluation"


def build_image() -> None:
    """Snapshot the working tree, install the Linux tools, and publish the image."""
    root = Path(__file__).resolve().parent
    checkout = root / "strobealign-evaluation"
    if not (checkout / ".git").exists() or not (checkout / "Snakefile").is_file():
        raise FileNotFoundError(f"Clone NBISweden/strobealign-evaluation into {checkout} first.")
    # Git supplies the paths, but the archive reads their current contents from
    # disk. This includes local edits and new files that Git does not ignore.
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=checkout
    ).decode().split("\0")

    with TemporaryDirectory() as temp_dir:
        source = Path(temp_dir) / "strobealign-source.tar"
        # The manifest lives outside the checkout locally. Package both in one
        # archive so pixi.toml and Snakefile sit side by side in the image.
        # Preserve symlinks to data that will only exist at runtime.
        with tarfile.open(source, "w", dereference=False) as archive:
            archive.add(root / "pixi.toml", arcname="pixi.toml")
            for name in sorted(set(filter(None, files))):
                relative = Path(name)
                if {".pixi", ".venv", "__pycache__"}.intersection(relative.parts):
                    continue
                path = checkout / relative
                if path.is_file() or path.is_symlink():
                    archive.add(path, arcname=name, recursive=False)

        # Send only the archive as build input. The worker's working directory
        # must match the checkout root so Snakemake can resolve relative paths.
        with modal.enable_output():
            image = (
                modal.Image.from_dockerfile(root / "Dockerfile", platform="linux/amd64", ignore=["**"])
                .add_local_file(source, "/tmp/strobealign-source.tar", copy=True)
                .workdir(WORKSPACE)
                .run_commands(
                    "tar -xf /tmp/strobealign-source.tar && rm /tmp/strobealign-source.tar",
                    # Pixi resolves Linux dependencies remotely. The local
                    # uv.lock covers the launcher and Modal SDK.
                    "pixi install",
                    # The MCS rules call python -m saeval. Its dependencies
                    # already come from Pixi, but the local package needs installing.
                    f"uv pip install --python {WORKSPACE}/.pixi/envs/default/bin/python "
                    f"--no-deps --editable {WORKSPACE}",
                    # Fail the build if Python imports a different checkout
                    # or if Snakemake cannot start in the installed environment.
                    "pixi run --as-is python -c 'import saeval; from pathlib import Path; "
                    "assert Path(saeval.__file__).resolve().is_relative_to(Path.cwd() / \"src\"), saeval.__file__'",
                    "pixi run --as-is snakemake --version",
                )
            )
            image.build()
            image.publish(IMAGE_NAME)
    print(f"Published Modal image {IMAGE_NAME}.")


if __name__ == "__main__":
    build_image()
