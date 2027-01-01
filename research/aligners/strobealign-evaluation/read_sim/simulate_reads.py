"""Prepare simulated DNA reads for benchmarking read aligners on Modal.

Run from read_sim/ after setting up Modal and cloning strobealign-evaluation
as described in README.md. Choose one command:

    # First run: build the image from the local checkout, then simulate.
    uv run --locked python simulate_reads.py --build

    # Use an existing image, including when resuming an interrupted run.
    uv run --locked python simulate_reads.py

Your computer submits the job and streams logs until it finishes. Modal
workers run Snakemake using the Snakefile baked into strobealign-eval-runtime.
They download and index reference genomes, then generate reads for every
genome, simulation setting, and read length in the default workflow.

How the work is split
---------------------
Modal runs one simulation batch per (genome, dataset) pair with missing
outputs. For example, 7 genomes and 3 datasets (sim0, sim4, sim6) give
21 simulation batches on an empty volume. Reference downloads and the
shared Mason build are separate jobs.

    CHM13 + sim0  -> one worker for all missing sim0 read lengths
    CHM13 + sim4  -> one worker for all missing sim4 read lengths
    CHM13 + sim6  -> one worker for all missing sim6 read lengths

Each worker runs Snakemake once. Snakemake schedules individual tasks
within that worker's CPU and memory limits. Grouping lengths this way
lets them share one local reference and, for Mason, one set of variants.

The strobealign-data volume stores references under inputs/genomes/ and
read libraries under inputs/datasets/. Each library contains FASTQ reads
and a truth file recording where those reads came from. Reruns skip
libraries when all expected files exist, even if you rebuilt the image.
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

if __package__:
    from .build_image import IMAGE_NAME, WORKSPACE, build_image
else:
    from build_image import IMAGE_NAME, WORKSPACE, build_image


# Each container has its own writable checkout. Only files copied to the
# mounted volume survive the worker and can be reused by later runs.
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
    """Run the requested targets from the image's workflow root using Pixi."""
    return subprocess.run(
        ["pixi", "run", "--as-is", "snakemake", f"--cores={cores}", *options, "--", *targets],
        cwd=CHECKOUT,
        check=check,
    )


def simulation_batches():
    """Turn the Snakefile's flat list of output paths into a two-level plan.

    Example (paths abbreviated):

        batches[("CHM13", "sim4")]
            "CHM13-100" -> [1.fastq.gz, 2.fastq.gz, truth.bam, ...]
            "CHM13-150" -> [1.fastq.gz, 2.fastq.gz, truth.bam, ...]

    The outer key determines which files share a Modal worker. Each inner
    key groups the files for one read length so we can resume by library.
    The image's Snakefile determines which lengths exist for each batch.
    """
    # Ask Snakemake to expand the first rule's inputs for us. Targeting only
    # this temporary rule lists the paths without generating the reads here.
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

    # Parse datasets/<dataset>/<genome>-<length>/<filename>. Split at the
    # last hyphen so a genome name can itself contain hyphens.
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
    """Return the volume-relative paths of the reference FASTA and its index."""
    return f"genomes/{genome}.fa", f"genomes/{genome}.fa.fai"


def has_files(root, files):
    """Check completeness by file presence only, regardless of simulation settings."""
    return all((root / name).is_file() for name in files)


def stage(files):
    """Copy shared inputs into the paths Snakemake expects on local disk."""
    for name in files:
        destination = CHECKOUT / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(INPUTS / name, destination)


def publish(files):
    """Copy finished outputs to the shared volume and commit this worker's changes."""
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
    """Ensure the volume contains both the genome sequence and its FASTA index."""
    volume.reload()
    fasta, fai = reference_files(genome)
    if has_files(INPUTS, (fasta, fai)):
        return
    # With no saved FASTA, Snakemake normally downloads the reference.
    # A saved FASTA only needs indexing, and chrY comes from the CHM13 FASTA.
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
    """Build the two SeqAn tools once for all workers that simulate variants."""
    volume.reload()
    if not has_files(INPUTS, MASON_FILES):
        run_snakemake(8, MASON_FILES)
        publish(MASON_FILES)


def uses_mason(dataset):
    """SIM0 uses readsimulator.py. The other numbered SIM datasets use Mason."""
    return dataset.startswith("sim") and dataset != "sim0"


@app.function(**FUNCTION_OPTIONS, cpu=SIMULATION_CORES, memory=96 * 1024, single_use_containers=True)
def simulate(genome: str, dataset: str, libraries: list[list[str]]) -> None:
    """Run a single batch. Each item in libraries lists one length's output paths."""
    # Refresh after the reference and Mason workers commit their outputs.
    volume.reload()
    pending = [files for files in libraries if not has_files(INPUTS, files)]
    if not pending:
        return
    stage(reference_files(genome))
    if uses_mason(dataset):
        stage(MASON_FILES)
    # Flatten the libraries into one Snakemake target list. Snakemake can now
    # share the variant-generation rule across lengths and run independent
    # rules in parallel within the four-core, 90,000 MB scheduling budget.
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
    # check=False defers any Snakemake error until after we save every library
    # that finished. The next run will retry only the incomplete libraries.
    complete = [files for files in pending if has_files(CHECKOUT, files)]
    if complete:
        publish([file for files in complete for file in files])
    print(f"{genome}/{dataset}: published {len(complete)}/{len(pending)} pending libraries.")
    result.check_returncode()
    if len(complete) != len(pending):
        raise RuntimeError(f"{genome}/{dataset}: Snakemake left missing outputs.")


@app.function(**FUNCTION_OPTIONS, cpu=1, memory=1024)
async def prepare_datasets() -> None:
    """Coordinate the remote workers for one invocation of the launcher.

    Compare the Snakefile's expected outputs with the shared volume. Prepare
    each missing reference once, then start one simulation worker per genome
    and dataset. Each worker handles all missing read lengths for that pair.
    """
    await volume.reload.aio()
    batches = simulation_batches()
    genomes = {genome for genome, _ in batches}
    if "chrY" in genomes and not (INPUTS / reference_files("chrY")[0]).is_file():
        genomes.add("CHM13")
    # A missing file puts its entire library back in the batch. For example,
    # if only CHM13-150/truth.bam is missing in sim4, the CHM13/sim4 worker
    # regenerates the 150-base library and skips every other completed length.
    pending = {
        (genome, dataset): [files for files in libraries.values() if not has_files(INPUTS, files)]
        for (genome, dataset), libraries in batches.items()
    }
    # Drop empty batches so a fully populated volume starts no simulation workers.
    pending = {batch: libraries for batch, libraries in pending.items() if libraries}

    # Store one task per reference so all datasets for a genome can await the
    # same download. Extracting chrY also depends on the CHM13 reference.
    references = {}

    async def prepare(genome):
        """Wait for CHM13 if needed before starting the reference worker."""
        if genome == "chrY" and "CHM13" in references:
            await references["CHM13"]
        await prepare_reference.remote.aio(genome)

    for genome in sorted(genomes):
        if not has_files(INPUTS, reference_files(genome)):
            references[genome] = asyncio.create_task(prepare(genome))

    mason = None
    if any(uses_mason(dataset) for _, dataset in pending) and not has_files(INPUTS, MASON_FILES):
        mason = asyncio.create_task(prepare_mason.remote.aio())

    # SIM0 can start while Mason builds, and each genome can start as soon as
    # its own reference is ready, even if other downloads are still running.
    async def run_batch(genome, dataset, libraries):
        """Wait for just the inputs needed by this simulation worker."""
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


def main() -> None:
    """Launch from the local machine and optionally return after submission."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--build", action="store_true",
        help="Run build_image.py first to publish the local workflow and pixi.toml.",
    )
    parser.add_argument(
        "--detach", action="store_true",
        help="Exit after submission and follow the strobealign-datasets app in the Modal dashboard.",
    )
    args = parser.parse_args()
    # Even with --detach, finish publishing before Modal resolves the image
    # name for the new workers. Only dataset generation runs in the background.
    if args.build:
        build_image()
    with modal.enable_output(), app.run(detach=args.detach):
        if args.detach:
            call = prepare_datasets.spawn()
            print(f"Submitted Modal function call {call.object_id}.")
        else:
            prepare_datasets.remote()


if __name__ == "__main__":
    main()
