"""Generate the MCS input datasets with the root Snakefile.

Build the Dockerfile on Modal once:
    uv run --locked python modal_strobealign_build.py

Submit the download and simulation job to Modal:
    python modal_strobealign_dl.py
    python modal_strobealign_dl.py --detach

Each worker runs Snakemake on local SSD in the baked checkout. The shared
volume stores finished references and libraries under /strobealign-data/inputs.
"""

import argparse
import asyncio
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from modal_strobealign_build import IMAGE_NAME, WORKSPACE


CHECKOUT = Path(WORKSPACE)
DATA_ROOT = Path("/strobealign-data")
VOLUME_NAME = "strobealign-data"
INPUTS = DATA_ROOT / "inputs"
MASON_FILES = ("mason/mason_variator", "mason/mason_simulator")
SIMULATION_CORES = 4
# The references and Mason binaries are staged as inputs to these rules.
SIMULATION_RULES = (
    "sim0", "sim0_long", "mason_variator", "mason_simulator", "mason_simulator_long",
    "count_reads_se", "count_reads_pe", "pbsim", "pbsim_hifi", "ccs", "download_pbsim_models",
)


app = modal.App("strobealign-datasets")
image = modal.Image.from_name(IMAGE_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, version=2, create_if_missing=True)
FUNCTION_OPTIONS = dict(
    image=image,
    volumes={str(DATA_ROOT): volume},
    timeout=24 * 60 * 60,
    serialized=True,
    include_source=False,
)


def run_snakemake(cores, targets, *options, check=True):
    return subprocess.run(
        ["pixi", "run", "--as-is", "snakemake", f"--cores={cores}", *options, "--", *targets],
        cwd=CHECKOUT,
        check=check,
    )


def simulation_batches():
    # The root Snakefile's first rule declares every default output. Read its
    # inputs so the fan-out follows the baked workflow's genomes and lengths.
    with TemporaryDirectory(prefix="modal-plan-", dir=CHECKOUT) as temp_dir:
        plan = Path(temp_dir) / "plan.smk"
        targets = Path(temp_dir) / "targets.json"
        plan.write_text(
            f"include: {json.dumps(str(CHECKOUT / 'Snakefile'))}\n"
            "rule modal_plan:\n"
            f"    output: {json.dumps(str(targets))}\n"
            "    run:\n"
            "        import json\n"
            "        with open(output[0], 'w') as handle:\n"
            "            json.dump(list(next(iter(workflow.rules)).input), handle)\n"
        )
        run_snakemake(1, [str(targets)], "--snakefile", str(plan))
        outputs = json.loads(targets.read_text())

    batches = defaultdict(lambda: defaultdict(list))
    for target in outputs:
        parts = Path(target).parts
        if len(parts) != 4 or parts[0] != "datasets" or ".." in parts:
            raise ValueError(f"Unexpected root workflow target: {target}")
        _, dataset, library, _ = parts
        genome, separator, length = library.rpartition("-")
        if not genome or not separator or not length.isdecimal():
            raise ValueError(f"Expected a genome and read length in {target}")
        batches[genome, dataset][library].append(target)
    if not batches:
        raise ValueError("The root workflow has no simulation targets.")
    return batches


def reference_files(genome):
    return f"genomes/{genome}.fa", f"genomes/{genome}.fa.fai"


def has_files(root, files):
    return all((root / name).is_file() for name in files)


def stage(files):
    for name in files:
        destination = CHECKOUT / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(INPUTS / name, destination)


def publish(files):
    INPUTS.mkdir(parents=True, exist_ok=True)
    # Move files into place only after each copy finishes. Workers own
    # different output paths and commit independently.
    with TemporaryDirectory(prefix=".publish-", dir=INPUTS) as temp_dir:
        staged = Path(temp_dir) / "output"
        for name in files:
            destination = INPUTS / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(CHECKOUT / name, staged)
            staged.replace(destination)
    volume.commit()


@app.function(**FUNCTION_OPTIONS, cpu=4, memory=32 * 1024, single_use_containers=True)
def prepare_reference(genome: str) -> None:
    volume.reload()
    fasta, fai = reference_files(genome)
    if has_files(INPUTS, (fasta, fai)):
        return
    options = []
    if has_files(INPUTS, (fasta,)):
        stage((fasta,))
        options = ["--allowed-rules", "samtools_faidx"]
    elif genome == "chrY":
        stage(reference_files("CHM13"))
        options = ["--allowed-rules", "extract_chry", "samtools_faidx"]
    run_snakemake(4, (fasta, fai), *options)
    publish((fasta, fai))


@app.function(**FUNCTION_OPTIONS, cpu=8, memory=32 * 1024, single_use_containers=True)
def prepare_mason() -> None:
    volume.reload()
    if not has_files(INPUTS, MASON_FILES):
        run_snakemake(8, MASON_FILES)
        publish(MASON_FILES)


def uses_mason(dataset):
    return dataset.startswith("sim") and dataset != "sim0"


@app.function(**FUNCTION_OPTIONS, cpu=SIMULATION_CORES, memory=96 * 1024, single_use_containers=True)
def simulate(genome: str, dataset: str, libraries: list[list[str]]) -> None:
    volume.reload()
    pending = [files for files in libraries if not has_files(INPUTS, files)]
    if not pending:
        return
    stage(reference_files(genome))
    if uses_mason(dataset):
        stage(MASON_FILES)
    # All lengths in this worker share one local FASTA and, for Mason, one VCF.
    # Use the workflow's Slurm memory estimates to limit concurrent Mason jobs.
    result = run_snakemake(
        SIMULATION_CORES,
        [file for files in pending for file in files],
        "--keep-going",
        "--allowed-rules", *SIMULATION_RULES,
        "--resources", "mem_mb=90000",
        "--default-resources", "mem_mb=2000",
        "--set-resources", "mason_variator:mem_mb=16000", "mason_simulator:mem_mb=32000",
        "mason_simulator_long:mem_mb=32000", "ccs:mem_mb=32000",
        check=False,
    )
    # Keep complete libraries even when another length in this batch fails.
    complete = [files for files in pending if has_files(CHECKOUT, files)]
    if complete:
        publish([file for files in complete for file in files])
    print(f"{genome}/{dataset}: published {len(complete)}/{len(pending)} pending libraries.")
    result.check_returncode()
    if len(complete) != len(pending):
        raise RuntimeError(f"{genome}/{dataset}: Snakemake left missing outputs.")


@app.function(**FUNCTION_OPTIONS, cpu=1, memory=1024)
async def dl() -> None:
    """Start simulation batches as soon as their shared inputs are ready."""
    await volume.reload.aio()
    batches = simulation_batches()
    genomes = {genome for genome, _ in batches}
    if "chrY" in genomes and not (INPUTS / reference_files("chrY")[0]).is_file():
        genomes.add("CHM13")
    pending = {
        (genome, dataset): [files for files in libraries.values() if not has_files(INPUTS, files)]
        for (genome, dataset), libraries in batches.items()
    }
    pending = {batch: libraries for batch, libraries in pending.items() if libraries}

    references = {}

    async def prepare(genome):
        if genome == "chrY" and "CHM13" in references:
            await references["CHM13"]
        await prepare_reference.remote.aio(genome)

    for genome in sorted(genomes):
        if not has_files(INPUTS, reference_files(genome)):
            references[genome] = asyncio.create_task(prepare(genome))

    mason = None
    if any(uses_mason(dataset) for _, dataset in pending) and not has_files(INPUTS, MASON_FILES):
        mason = asyncio.create_task(prepare_mason.remote.aio())

    async def run_batch(genome, dataset, libraries):
        if genome in references:
            await references[genome]
        if mason and uses_mason(dataset):
            await mason
        await simulate.remote.aio(genome, dataset, libraries)

    print(f"Preparing {len(references)} references and running {len(pending)} simulation batches.")
    jobs = list(references.values())
    if mason:
        jobs.append(mason)
    jobs.extend(run_batch(*batch, libraries) for batch, libraries in pending.items())
    # Let independent batches finish and commit even when a worker fails.
    results = await asyncio.gather(*jobs, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException) and not isinstance(result, Exception):
            raise result
    errors = [result for result in results if isinstance(result, Exception)]
    if errors:
        raise ExceptionGroup("Dataset generation failed. Rerun to finish missing libraries.", errors)
    print(f"All default references and simulation libraries are available at {INPUTS}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detach", action="store_true", help="Submit and exit while Modal runs the job.")
    args = parser.parse_args()
    with modal.enable_output(), app.run(detach=args.detach):
        if args.detach:
            call = dl.spawn()
            print(f"Submitted Modal function call {call.object_id}.")
        else:
            dl.remote()
