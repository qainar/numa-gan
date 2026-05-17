#!/usr/bin/env bash
# Runs the rest of the pipeline after Experiment 1 has finished.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="/Users/qainar/Documents/gans/.venv/bin/python"

echo "[$(date)] Starting Experiment 2"
$PYTHON -u src/train.py --experiment 2 --epochs 300 > results/exp2_log.txt 2>&1

echo "[$(date)] Starting Experiment 3"
$PYTHON -u src/train.py --experiment 3 --epochs 300 > results/exp3_log.txt 2>&1

echo "[$(date)] Running evaluation"
$PYTHON -u src/evaluate.py > results/evaluate_log.txt 2>&1

echo "[$(date)] Rendering plots"
$PYTHON -u src/visualize.py > results/visualize_log.txt 2>&1

echo "[$(date)] Done."
