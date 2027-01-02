#!/bin/bash
set -euo pipefail

chown root:root /tests /logs/verifier
chmod 755 /tests /logs/verifier
rm -f -- /logs/verifier/reward.txt /logs/verifier/reward.json
cd /tests
echo '{"valid":0,"reward":0}' > /logs/verifier/reward.json

scratch=$(mktemp -d)
chown agent:agent "$scratch"
# Let uv create a fresh scratch .venv from the submitted project.
runuser -u agent -- find /app -mindepth 1 -maxdepth 1 ! -name .venv \
    -exec cp -R -t "$scratch" -- {} + || exit 0
runuser -u agent -- rm -f -- "$scratch/circle_packing.json" || exit 0
(cd "$scratch" && runuser -u agent -- uv run python main.py) || exit 0
runuser -u agent -- head -c 65536 "$scratch/circle_packing.json" > circle_packing.json || exit 0

uv run evaluate.py
uv run python -c '
import json
from pathlib import Path
result = json.loads(Path("results.json").read_text())
rewards = {"valid": int(result["correct"]), "reward": result["combined_score"]}
Path("/logs/verifier/reward.json").write_text(json.dumps(rewards, allow_nan=False))
'

