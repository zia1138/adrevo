# Simulate reads on Modal

Run these commands from `read_sim/` with Git, uv, and an authenticated Modal
account. For first-time Modal setup, run `uv run --locked modal setup`.

## 1. Clone the evaluation workflow

```bash
git clone --branch main https://github.com/NBISweden/strobealign-evaluation.git
```

Already have the checkout on `main`? Run `git -C strobealign-evaluation pull --ff-only`
instead. The repository's [Snakefile](strobealign-evaluation/Snakefile) defines
the reference genomes, simulation settings, and read lengths.

## 2. Build the Modal image

```bash
uv run --locked python build_image.py
```

[build_image.py](build_image.py) uses the [Dockerfile](Dockerfile) to bake the
local checkout and [pixi.toml](pixi.toml) into **`strobealign-eval-runtime`**.
Modal installs Snakemake and the other dependencies inside the image.
Rebuild after changing the checkout or dependencies.

## 3. Simulate reads and save them on Modal

After the image build finishes, run this on your computer:

```bash
uv run --locked python simulate_reads.py
```

[simulate_reads.py](simulate_reads.py) submits the job to Modal and streams
logs until it finishes. Add `--detach` to close your terminal after submission.
To combine steps 2 and 3, run `uv run --locked python simulate_reads.py --build`.

Modal workers run Snakemake using the workflow saved in the image. They
download and index the reference genomes, then generate simulated DNA reads
and record where each read came from. Later benchmarks use those known
positions to check an aligner's predictions.

**The command covers all default genomes, datasets, and read lengths in the
Snakefile.** If the job stops, rerun the same command. It skips libraries
whose expected files already exist, even after an image rebuild.

The **`strobealign-data` Modal volume** stores the outputs under `inputs/`
so later benchmarks can reuse them.

| Volume path | Contents |
| --- | --- |
| `inputs/genomes/` | Reference FASTA files and their indexes |
| `inputs/mason/` | Compiled Mason simulation tools |
| `inputs/datasets/<dataset>/<genome>-<length>/` | Simulated FASTQ reads, ground-truth BAM, and short-read counts |

For example, `inputs/datasets/sim4/CHM13-150/` contains the paired 150-base
reads for CHM13 under SIM4 and their known alignment positions.

## Optional: inspect a running worker

Find a container for the `strobealign-datasets` app and use its ID below.

```bash
uv run --locked modal container list
uv run --locked modal container exec --pty ta-YOUR-CONTAINER-ID /bin/bash
```

Inside the worker, look in `/workspace/strobealign-evaluation/` for work in
progress and `/strobealign-data/inputs/` for saved outputs.
