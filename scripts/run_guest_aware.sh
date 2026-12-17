#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
[[ -x "$PYTHON" ]] || { echo 'Missing project .venv'; exit 1; }
"$PYTHON" -c 'import numpy, torch, gymnasium, pyrct2'
DATA_ROOT="${EXPERIMENT_DATA_ROOT:-$PWD/../OpenRCT2_Experiment_Data}"
BASELINE="$DATA_ROOT/baseline_saves/RL_Economic_Baseline.park"
[[ -f "$BASELINE" ]] || { echo "Missing protected baseline: $BASELINE"; exit 1; }
mkdir -p "$DATA_ROOT/results"
RUN="$DATA_ROOT/results/integrated_v1.4_$(date -u +%Y%m%dT%H%M%SZ)"
extra=()
[[ -z "${FINANCE_STORE:-}" ]] || extra+=(--finance-store "$FINANCE_STORE")
echo "v1.4 (historical v0.9.0) stock engine, guest-aware strategic controller and new hierarchical Double DQN; output: $RUN"
PYTHONUNBUFFERED=1 "$PYTHON" scripts/run_guest_aware.py --baseline "$BASELINE" --output "$RUN" --budget-hours "${RUN_BUDGET_HOURS:-8}" --train-episodes "${TRAIN_EPISODES:-4}" ${extra[@]+"${extra[@]}"} "$@" 2>&1 | tee "$RUN.log"
