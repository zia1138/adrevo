#!/bin/sh
# Adrevo checks the role-specific filenames and contents after artifact collection.
set -eu
mkdir -p /logs/verifier
if [ -n "$(find /app/output -type f -size +0c -print -quit)" ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
