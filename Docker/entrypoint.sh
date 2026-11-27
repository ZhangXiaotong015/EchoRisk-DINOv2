#!/usr/bin/env bash
# entrypoint.sh — runs once, no arguments, per the harness contract in
# docs/HARNESS_SPEC.md. Do not add required CLI flags or interactive
# prompts; the evaluation server invokes this with none.

set -euo pipefail

if [[ ! -f /input/manifest.csv ]]; then
  echo "error: /input/manifest.csv not found. Check the input mount." >&2
  exit 1
fi

mkdir -p /output

set +e
cd /app/dino_v2
### task1 ###
# python3 -m dinov2.train.inference_echorisk_task1
### task2 ###
# python3 -m dinov2.train.inference_echorisk_task2
### task3 ###
python3 -m dinov2.train.inference_echorisk_task3
EXIT_CODE=$?
set -e

if [[ ${EXIT_CODE} -ne 0 ]]; then
  echo "error: inference_echorisk_task3.py exited with code ${EXIT_CODE}." >&2
  exit "${EXIT_CODE}"
fi

if [[ ! -s /output/predictions.csv ]]; then
  echo "error: /output/predictions.csv was not written or is empty." >&2
  exit 1
fi

exit 0
