"""Run the CHM13 MCS benchmark with `python modal_strobealign_chm13.py`.

Each read length and dataset pair runs in its own container with both
single-end and paired-end evaluation. Use `--dry-run` to check the Snakemake
job plans against the saved inputs.
"""

import argparse
import csv
import json
import shutil
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import modal

from modal_strobealign_build import WORKSPACE
from modal_strobealign_dl import DATA_ROOT, image, volume


app = modal.App("strobealign-mcs-chm13")
CHECKOUT = Path(WORKSPACE)
CONFIG = "chm13.yaml"
CORES = 16
READ_LENGTHS = (500, 300, 200, 150, 100, 75, 50)
DATASETS = ("sim0", "sim4", "sim6")
ENDS = ("se", "pe")
SHARDS = tuple(product(READ_LENGTHS, DATASETS))
PIXI = ("pixi", "run", "--as-is")


@app.function(
    image=image,
    volumes={str(DATA_ROOT): volume},
    cpu=CORES,
    memory=32 * 1024,
    timeout=24 * 60 * 60,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def chm13(run_id: str, length: int, dataset: str, dry_run: bool = False) -> None:
    inputs = DATA_ROOT / "inputs"
    mcs = CHECKOUT / "mcs"
    if not all((inputs / name).is_dir() for name in ("genomes", "datasets")):
        raise FileNotFoundError(f"Expected genomes/ and datasets/ under {inputs}.")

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
    if sorted(config["read-lengths"]) != sorted(READ_LENGTHS) or sorted(config["datasets"]) != sorted(DATASETS):
        raise ValueError(f"Update READ_LENGTHS and DATASETS to match {CONFIG}.")
    if set(config.get("ends", ENDS)) != set(ENDS):
        raise ValueError(f"Expected single-end and paired-end evaluation in {CONFIG}.")
    override = mcs / "chm13-shard.yaml"
    override.write_text(json.dumps({"read-lengths": [length], "datasets": [dataset]}))
    print(f"Running CHM13 {dataset}, {length} bp, with both end types.")

    if dry_run:
        # A dry run only needs to see the input paths. Avoid copying large reads.
        for name in ("genomes", "datasets"):
            (CHECKOUT / name).symlink_to(inputs / name, target_is_directory=True)
    else:
        for genome in config["genomes"]:
            reference = Path("genomes") / f"{genome}.fa"
            (CHECKOUT / reference).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(inputs / reference, CHECKOUT / reference)
            library = Path("datasets") / dataset / f"{genome}-{length}"
            shutil.copytree(inputs / library, CHECKOUT / library)

    command = [*PIXI, "snakemake", f"--cores={CORES}", "--printshellcmds"]
    if dry_run:
        command.append("--dry-run")
    subprocess.run(
        [*command, "--configfile", CONFIG, override.name, "--", "result.csv"], cwd=mcs, check=True
    )

    if not dry_run:
        shards = DATA_ROOT / "results" / "chm13-shards" / run_id
        shards.mkdir(parents=True, exist_ok=True)
        destination = shards / f"{length}-{dataset}.csv"
        shutil.copy2(mcs / "result.csv", destination)
        volume.commit()
        print(f"Saved {destination}")


@app.function(
    image=image,
    volumes={str(DATA_ROOT): volume},
    serialized=True,
    include_source=False,
)
def merge_results(run_id: str) -> None:
    volume.reload()
    results = DATA_ROOT / "results"
    shards = results / "chm13-shards" / run_id
    with TemporaryDirectory(dir=results) as staging:
        merged = Path(staging) / "chm13.csv"
        with merged.open("w", newline="") as output:
            writer = csv.writer(output)
            header = None
            for length, dataset in SHARDS:
                shard = f"{length}-{dataset}"
                with (shards / f"{shard}.csv").open(newline="") as source:
                    reader = csv.reader(source)
                    columns = next(reader)
                    if header is None:
                        header = columns
                        writer.writerow(header)
                    if columns != header:
                        raise ValueError(f"Shard {shard} has an unexpected CSV header.")
                    length_column = header.index("read_length")
                    dataset_column = header.index("dataset")
                    ends_column = header.index("ends")
                    seen_ends = set()
                    for row in reader:
                        if int(row[length_column]) != length or row[dataset_column] != dataset:
                            raise ValueError(f"Shard {shard} contains an unexpected read length or dataset.")
                        seen_ends.add(row[ends_column])
                        writer.writerow(row)
                    if seen_ends != set(ENDS):
                        raise ValueError(f"Shard {shard} must contain single-end and paired-end results.")
        merged.replace(results / merged.name)
    volume.commit()
    print(f"Saved {results / 'chm13.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check the job plan without running it.")
    args = parser.parse_args()
    #with modal.enable_output(), app.run():
    with app.run():
        run_id = uuid4().hex
        calls = [
            chm13.spawn(run_id, length, dataset, dry_run=args.dry_run)
            for length, dataset in SHARDS
        ]
        for call in calls:
            call.get()
        if not args.dry_run:
            merge_results.remote(run_id)
