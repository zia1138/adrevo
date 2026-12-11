"""Compare clean f6e725c and the modified ./strobealign on CHM13.

Run with `python modal_strobealign_chm13_syncmer.py` after preparing the
strobealign-data volume. Use --dry-run to check one shard, or --verbose to
stream Modal logs for a full run.
"""

import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tarfile
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import modal

from modal_strobealign_build import WORKSPACE
from modal_strobealign_dl import DATA_ROOT, image, volume


SOURCE = Path(__file__).resolve().parent / "strobealign"
BASELINE = "f6e725c"
CHECKOUT = Path(WORKSPACE)
MCS = CHECKOUT / "mcs"
INPUTS = DATA_ROOT / "inputs"
RESULTS = DATA_ROOT / "results" / "chm13-syncmer"
PIXI = ("pixi", "run", "--as-is")
CORES = 16
ENDS = ("se", "pe")
MODES = ("map", "align")
SHARDS = tuple(product((500, 300, 200, 150, 100, 75, 50), ("sim0", "sim4", "sim6")))


def archive_source(source, directory):
    """Snapshot the clean baseline and the current working tree without changing either."""
    baseline = subprocess.check_output(["git", "rev-parse", BASELINE], cwd=source, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if head != baseline:
        raise ValueError(f"{source} must be based on {BASELINE} for this comparison. HEAD is {head[:12]}.")

    clean = directory / "clean.tar"
    subprocess.run(["git", "archive", "--format=tar", "-o", str(clean), baseline], cwd=source, check=True)

    modified = directory / "modified.tar"
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=source
    )
    # Archive working-tree contents, including dirty tracked files and new
    # source files. Normalize metadata so touching a file keeps the build cached.
    with tarfile.open(modified, "w") as archive:
        for name in sorted({os.fsdecode(path) for path in paths.split(b"\0") if path}):
            path = source / name
            if path.is_file() or path.is_symlink():
                info = archive.gettarinfo(str(path), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                if info.isfile():
                    with path.open("rb") as contents:
                        archive.addfile(info, contents)
                else:
                    archive.addfile(info)
    with modified.open("rb") as contents:
        digest = hashlib.file_digest(contents, "sha256").hexdigest()[:12]
    return clean, modified, f"syncmer-{digest}"


def bake_binary(base_image, archive, build_id):
    # Use the same release flags and lockfile policy for both builds. Keep
    # Cargo's target directory out of the image layer.
    destination = shlex.quote(str(MCS / "bin" / "strobealign" / build_id))
    return base_image.add_local_file(archive, "/tmp/strobealign-source.tar", copy=True).run_commands(
        "set -eu; "
        'source=$(mktemp -d); '
        'trap \'rm -rf "$source" /tmp/strobealign-source.tar\' EXIT; '
        'tar -xf /tmp/strobealign-source.tar -C "$source"; '
        f"cd {shlex.quote(str(CHECKOUT))}; "
        "RUSTFLAGS='-C target-cpu=x86-64-v2' pixi run --as-is cargo build "
        '--release --locked --bin strobealign --manifest-path "$source/Cargo.toml" '
        '--target-dir "$source/target"; '
        f'install -D -m 755 "$source/target/release/strobealign" {destination}'
    )


def versions(modified_id):
    return [
        {"commit": BASELINE, "name": f"strobealign {BASELINE} (clean)", "color": "tab:purple"},
        {"commit": modified_id, "name": "strobealign (modified syncmers)", "color": "tab:brown"},
    ]


def read_chm13_config():
    config = json.loads(subprocess.check_output(
        [
            *PIXI, "python", "-c",
            "import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1]))))",
            "chm13.yaml",
        ],
        cwd=MCS,
    ))
    if (
        set(SHARDS) != set(product(config["read-lengths"], config["datasets"]))
        or config["genomes"] != ["CHM13"]
        or set(config.get("ends", ENDS)) != set(ENDS)
        or set(config.get("modes", MODES)) != set(MODES)
    ):
        raise ValueError("The baked chm13.yaml does not match the comparison settings.")
    return config


def benchmark_shard(run_id: str, modified_id: str, length: int, dataset: str, dry_run: bool) -> None:
    read_chm13_config()
    for version in versions(modified_id):
        binary = MCS / "bin" / "strobealign" / version["commit"]
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise FileNotFoundError(f"Missing baked executable {binary}.")

    override = MCS / "syncmer-shard.yaml"
    override.write_text(json.dumps({
        "read-lengths": [length],
        "datasets": [dataset],
        "programs": [],
        "versions": versions(modified_id),
    }, indent=2) + "\n")

    library = Path("datasets") / dataset / f"CHM13-{length}"
    reference = Path("genomes/CHM13.fa")
    # Stage only this shard's inputs. Symlinks suffice for a dry run.
    for relative in (reference, *(library / name for name in (
        "1.fastq.gz", "2.fastq.gz", "truth.bam", "se.readcount.txt", "pe.readcount.txt",
    ))):
        source = INPUTS / relative
        if not source.is_file():
            raise FileNotFoundError(f"Missing benchmark input {source}.")
        destination = CHECKOUT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if dry_run:
            destination.symlink_to(source)
        else:
            shutil.copy2(source, destination)

    # Keep timed strobealign jobs from competing with one another inside a
    # shard. Accuracy and CSV jobs can still use the remaining cores.
    command = [
        *PIXI, "snakemake", f"--cores={CORES}",
        "--resources", "timed_jobs=1",
        "--set-resources",
        "strobealign_single_end:timed_jobs=1", "strobealign_paired_end:timed_jobs=1",
        "strobealign_paf_single_end:timed_jobs=1", "strobealign_paf_paired_end:timed_jobs=1",
        "--configfile", "chm13.yaml", override.name,
    ]
    if dry_run:
        command.append("--dry-run")
    subprocess.run([*command, "--", "result.csv"], cwd=MCS, check=True)

    if not dry_run:
        shards = RESULTS / run_id / "shards"
        shards.mkdir(parents=True, exist_ok=True)
        shutil.copy2(MCS / "result.csv", shards / f"{length}-{dataset}.csv")
        volume.commit()


def merge_results(run_id: str, modified_id: str) -> None:
    volume.reload()
    run = RESULTS / run_id
    config = read_chm13_config()
    builds = versions(modified_id)
    tools = {f"strobealign-{build['commit']}" for build in builds}
    expected = set(product(tools, MODES, ENDS))
    with (MCS / "chm13.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames
        authors = list(reader)
    if {row["tool"] for row in authors} & tools:
        raise ValueError("The authors' CSV already contains a comparison build ID.")

    comparison = []
    for length, dataset in SHARDS:
        shard = run / "shards" / f"{length}-{dataset}.csv"
        with shard.open(newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != header:
                raise ValueError(f"Unexpected columns in {shard.name}.")
            rows = list(reader)
        if any((row["genome"], row["dataset"], row["read_length"]) != ("CHM13", dataset, str(length))
               for row in rows):
            raise ValueError(f"Unexpected genome, dataset, or read length in {shard.name}.")
        actual = {(row["tool"], row["mode"], row["ends"]) for row in rows}
        if len(rows) != len(expected) or actual != expected:
            raise ValueError(f"Expected one result per build, mode, and end type in {shard.name}.")
        comparison.extend(rows)

    for filename, rows in (("comparison.csv", comparison), ("chm13-syncmer.csv", authors + comparison)):
        with (run / filename).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
    config["versions"] = [*config.get("versions", []), *builds]
    # JSON is valid YAML and avoids reserializing the config in a second process.
    (run / "chm13-syncmer.yaml").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    volume.commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Build both binaries and check one shard.")
    parser.add_argument("--verbose", action="store_true", help="Stream Modal logs to the terminal.")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="strobealign-syncmer-") as temp_dir:
        clean, modified, modified_id = archive_source(SOURCE, Path(temp_dir))
        comparison_image = bake_binary(bake_binary(image, clean, BASELINE), modified, modified_id)
        app = modal.App("strobealign-mcs-chm13-syncmer")
        options = dict(volumes={str(DATA_ROOT): volume}, serialized=True, include_source=False)
        worker = app.function(
            **options, image=comparison_image, cpu=CORES, memory=32 * 1024,
            timeout=24 * 60 * 60, single_use_containers=True,
        )(benchmark_shard)
        merge = app.function(**options, image=image)(merge_results)

        run_id = uuid4().hex
        shards = SHARDS[:1] if args.dry_run else SHARDS
        print(f"Comparing {BASELINE} and {modified_id} in {len(shards)} shard(s).", flush=True)
        output = modal.enable_output() if args.verbose or args.dry_run else nullcontext()
        with output, app.run():
            calls = [
                worker.spawn(run_id, modified_id, length, dataset, args.dry_run)
                for length, dataset in shards
            ]
            for call in calls:
                call.get()
            if not args.dry_run:
                merge.remote(run_id, modified_id)
                print(f"Saved comparison, combined CSV, and plotting config to {RESULTS / run_id}.")


if __name__ == "__main__":
    main()
