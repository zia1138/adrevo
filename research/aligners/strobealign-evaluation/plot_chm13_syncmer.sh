#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == "--help" ]]; then
    printf 'Usage: %s RUN_ID\n' "${0##*/}"
    exit 0
fi
if [[ $# -ne 1 || ! $1 =~ ^[[:alnum:]_-]+$ ]]; then
    printf 'Usage: %s RUN_ID\n' "${0##*/}" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

run_id=$1
remote="results/chm13-syncmer/$run_id"
out="chm13-syncmer-$run_id"
mkdir -p "$out/figures"

# Reuse local copies on reruns so edits to the plotting YAML are preserved.
for file in chm13-syncmer.csv chm13-syncmer.yaml; do
    if [[ ! -f "$out/$file" ]]; then
        uv run --locked modal volume get strobealign-data "$remote/$file" "$out/$file"
    fi
done

plot_input=$(mktemp -d)
trap 'rm -rf -- "$plot_input"' EXIT

# Filter the CSV and the legend together. Keep the downloads available for reuse.
uv run --no-project --with pyyaml python - "$out" "$plot_input" <<'PY'
import csv
import sys
from pathlib import Path

import yaml

download, plot_input = map(Path, sys.argv[1:])
commit = "caa3745f"
tool = f"strobealign-{commit}"

with (download / "chm13-syncmer.csv").open(newline="") as source, \
     (plot_input / "chm13-syncmer.csv").open("w", newline="") as destination:
    reader = csv.DictReader(source)
    writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(
        row for row in reader
        if row["tool"] != tool and not row["tool"].startswith(f"{tool}-")
    )

config = yaml.safe_load((download / "chm13-syncmer.yaml").read_text())
config["versions"] = [version for version in config["versions"] if version["commit"] != commit]
(plot_input / "chm13-syncmer.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY

uv run --script read_sim/strobealign-evaluation/src/saeval/plots.py \
    --genome -c "$plot_input/chm13-syncmer.yaml" \
    "$plot_input/chm13-syncmer.csv" "$out/figures"

printf 'Plots saved to %s/%s/figures\n' "$PWD" "$out"
