#!/bin/bash
set -euo pipefail

chown root:root /tests /logs/verifier
chmod 755 /tests /logs/verifier
rm -f -- /logs/verifier/reward.txt /logs/verifier/reward.json
cd /tests
# The verifier uses its own project and never imports the agent's packages.
unset UV_PROJECT_ENVIRONMENT
echo '{"valid":0,"combined_score":0}' > /logs/verifier/reward.json

scratch=$(mktemp -d)
chown agent:agent "$scratch"
runuser -u agent -- cp -R /app/. "$scratch/" || exit 0
runuser -u agent -- rm -f -- "$scratch/circle_packing.json" || exit 0
(cd "$scratch" && runuser -u agent -- uv run python main.py) || exit 0
runuser -u agent -- head -c 65536 "$scratch/circle_packing.json" > circle_packing.json || exit 0

uv run evaluate.py
uv run python -c '
import json
result = json.load(open("results.json"))
print(json.dumps({"valid": int(result["correct"]), "combined_score": result["combined_score"]}))
' > /logs/verifier/reward.json

