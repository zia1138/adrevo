"""Generate the MCS input datasets with the root Snakefile.

Build the Dockerfile on Modal once:
    uv run --locked python modal_strobealign_build.py

Submit the download and simulation job to Modal:
    python modal_strobealign_dl.py

The workflow runs in /workspace on local SSD. After success, the genomes and
datasets are published together under /strobealign-data/inputs.
"""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from modal_strobealign_build import IMAGE_NAME


SNAKEMAKE_COMMAND = ["pixi", "run", "snakemake", "--cores=all"]
WORKSPACE = Path("/workspace")
DATA_ROOT = Path("/strobealign-data")
VOLUME_NAME = "strobealign-data"


app = modal.App("strobealign-datasets")
image = modal.Image.from_name(IMAGE_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, version=2, create_if_missing=True)


@app.function(
    image=image,
    volumes={str(DATA_ROOT): volume},
    cpu=4,
    memory=32 * 1024,
    timeout=24 * 60 * 60,
    serialized=True,
    include_source=False,
)
def dl() -> None:
    """Run the root workflow and publish its inputs for later MCS runs."""
    inputs = DATA_ROOT / "inputs"
    if inputs.is_dir():
        print(f"Using the completed dataset bundle at {inputs}.")
        return

    subprocess.run(
        SNAKEMAKE_COMMAND,
        cwd=WORKSPACE,
        check=True,
    )

    # Stage both directories before publishing. A failed copy must not leave
    # an inputs directory that later MCS runs could mistake for a finished bundle.
    with TemporaryDirectory(prefix=".inputs-", dir=DATA_ROOT) as temp_dir:
        staging = Path(temp_dir)
        for name in ("genomes", "datasets"):
            shutil.copytree(WORKSPACE / name, staging / name, symlinks=True)
        staging.rename(inputs)
    volume.commit()
    print(f"Published genomes and datasets to {inputs}.")


if __name__ == "__main__":
    with modal.enable_output(), app.run():
        dl.remote()
