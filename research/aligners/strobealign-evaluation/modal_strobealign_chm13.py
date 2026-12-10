"""Run the CHM13 MCS benchmark with `python modal_strobealign_chm13.py`.

Use `--dry-run` to check the Snakemake job plan against the saved inputs.
"""

import argparse
import json
import shutil
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from modal_strobealign_build import WORKSPACE
from modal_strobealign_dl import DATA_ROOT, image, volume


app = modal.App("strobealign-mcs-chm13")
CHECKOUT = Path(WORKSPACE)
CONFIG = "chm13.yaml"
CORES = 8
PIXI = ("pixi", "run", "--as-is")


@app.function(
    image=image,
    volumes={str(DATA_ROOT): volume},
    cpu=CORES,
    memory=64 * 1024,
    timeout=24 * 60 * 60,
    serialized=True,
    include_source=False,
)
def chm13(dry_run: bool = False) -> None:
    inputs = DATA_ROOT / "inputs"
    mcs = CHECKOUT / "mcs"
    if not all((inputs / name).is_dir() for name in ("genomes", "datasets")):
        raise FileNotFoundError(f"Expected genomes/ and datasets/ under {inputs}.")

    if dry_run:
        # A dry run only needs to see the input paths. Avoid copying large reads.
        for name in ("genomes", "datasets"):
            (CHECKOUT / name).symlink_to(inputs / name, target_is_directory=True)
    else:
        # Use the same YAML as Snakemake to select only this experiment's inputs.
        config = json.loads(
            subprocess.check_output(
                [
                    *PIXI, "python", "-c",
                    "import json, sys, yaml; from pathlib import Path; "
                    "print(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text())))",
                    CONFIG,
                ],
                cwd=mcs,
            )
        )
        for genome in config["genomes"]:
            reference = Path("genomes") / f"{genome}.fa"
            (CHECKOUT / reference).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(inputs / reference, CHECKOUT / reference)
        for dataset, genome, length in product(
            config["datasets"], config["genomes"], config["read-lengths"]
        ):
            library = Path("datasets") / dataset / f"{genome}-{length}"
            shutil.copytree(inputs / library, CHECKOUT / library)

    command = [*PIXI, "snakemake", "--cores", str(CORES), "--printshellcmds"]
    if dry_run:
        command.append("--dry-run")
    subprocess.run([*command, "--configfile", CONFIG, "--", "result.csv"], cwd=mcs, check=True)

    if not dry_run:
        results = DATA_ROOT / "results"
        results.mkdir(exist_ok=True)
        # Publish only after Snakemake and the copy both succeed.
        with TemporaryDirectory(dir=results) as staging:
            csv = Path(staging) / "chm13.csv"
            shutil.copy2(mcs / "result.csv", csv)
            csv.replace(results / csv.name)
        volume.commit()
        print(f"Saved {results / 'chm13.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check the job plan without running it.")
    args = parser.parse_args()
    with modal.enable_output(), app.run():
        chm13.remote(dry_run=args.dry_run)
