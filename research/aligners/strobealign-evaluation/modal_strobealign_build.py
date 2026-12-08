"""Build the named Modal image with `uv run --locked python modal_strobealign_build.py`."""

import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import modal


IMAGE_NAME = "strobealign-eval-runtime"
WORKSPACE = "/workspace/strobealign-evaluation"


def main() -> None:
    root = Path(__file__).resolve().parent
    checkout = root / "strobealign-evaluation"
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=checkout
    ).decode().split("\0")

    with TemporaryDirectory() as temp_dir:
        source = Path(temp_dir) / "strobealign-source.tar"
        # Package the project files, preserving the MCS symlinks. Build a fresh
        # Linux environment instead of copying package directories from the host.
        with tarfile.open(source, "w", dereference=False) as archive:
            archive.add(root / "pixi.toml", arcname="pixi.toml")
            for name in sorted(set(filter(None, files))):
                relative = Path(name)
                if {".pixi", ".venv", "__pycache__"}.intersection(relative.parts):
                    continue
                path = checkout / relative
                if path.is_file() or path.is_symlink():
                    archive.add(path, arcname=name, recursive=False)

        with modal.enable_output():
            image = (
                modal.Image.from_dockerfile(root / "Dockerfile", platform="linux/amd64", ignore=["**"])
                .add_local_file(source, "/tmp/strobealign-source.tar", copy=True)
                .workdir(WORKSPACE)
                .run_commands(
                    "tar -xf /tmp/strobealign-source.tar && rm /tmp/strobealign-source.tar",
                    # This checkout has no lockfile. Pixi generates one in the
                    # image alongside the Linux environment.
                    "pixi install",
                    # The MCS rules call python -m saeval. Its dependencies
                    # already come from Pixi, but the local package needs installing.
                    f"uv pip install --python {WORKSPACE}/.pixi/envs/default/bin/python "
                    f"--no-deps --editable {WORKSPACE}",
                    "pixi run --as-is python -c 'import saeval; from pathlib import Path; "
                    "assert Path(saeval.__file__).resolve().is_relative_to(Path.cwd() / \"src\"), saeval.__file__'",
                    "pixi run --as-is snakemake --version",
                )
            )
            image.build()
            image.publish(IMAGE_NAME)
    print(f"Published Modal image {IMAGE_NAME}.")


if __name__ == "__main__":
    main()
