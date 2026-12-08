"""Build the named Modal image with `uv run --locked python modal_strobealign_build.py`."""

import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import modal


IMAGE_NAME = "strobealign-eval-runtime"


def main() -> None:
    root = Path(__file__).resolve().parent
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
    ).decode().split("\0")

    with TemporaryDirectory() as temp_dir:
        source = Path(temp_dir) / "strobealign-source.tar"
        # Package the project files, preserving the MCS symlinks. Build a fresh
        # Linux environment instead of copying package directories from the host.
        with tarfile.open(source, "w", dereference=False) as archive:
            for name in sorted(set(filter(None, files))):
                relative = Path(name)
                if {".pixi", ".venv", "__pycache__"}.intersection(relative.parts):
                    continue
                path = root / relative
                if path.is_file() or path.is_symlink():
                    archive.add(path, arcname=name, recursive=False)

        with modal.enable_output():
            image = (
                modal.Image.from_dockerfile(root / "Dockerfile", platform="linux/amd64", ignore=["**"])
                .add_local_file(source, "/tmp/strobealign-source.tar", copy=True)
                .workdir("/workspace")
                .run_commands(
                    "tar -xf /tmp/strobealign-source.tar && rm /tmp/strobealign-source.tar",
                    "pixi install --locked",
                    # The MCS rules call python -m saeval. Its dependencies
                    # already come from Pixi, but the local package needs installing.
                    "uv pip install --python .pixi/envs/default/bin/python --no-deps --editable .",
                    "pixi run --as-is snakemake --version",
                )
            )
            image.build()
            image.publish(IMAGE_NAME)
    print(f"Published Modal image {IMAGE_NAME}.")


if __name__ == "__main__":
    main()
