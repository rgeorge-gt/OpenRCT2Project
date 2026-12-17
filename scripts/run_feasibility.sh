#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
[[ -x "$PYTHON" ]] || { echo 'Activate/reuse existing .venv'; exit 1; }
DATA_ROOT="${EXPERIMENT_DATA_ROOT:-$PWD/../OpenRCT2_Experiment_Data}"
BASELINE="$DATA_ROOT/baseline_saves/RL_Economic_Baseline.park"
[[ -f "$BASELINE" ]] || { echo "Missing protected baseline: $BASELINE"; exit 1; }
mkdir -p "$DATA_ROOT/results"
RUN="$DATA_ROOT/results/feasibility_v1.3_$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$RUN.log"
extra=()
[[ -z "${FINANCE_STORE:-}" ]] || extra+=(--finance-store "$FINANCE_STORE")
echo "v1.3 feasibility diagnostic (historical v0.8.0); stock engine; no training; results: $RUN"
PYTHONUNBUFFERED=1 "$PYTHON" scripts/run_feasibility.py --baseline "$BASELINE" --output "$RUN" --budget-hours "${RUN_BUDGET_HOURS:-4}" --ticks "${TICKS_PER_DECISION:-1024}" ${extra[@]+"${extra[@]}"} "$@" 2>&1 | tee "$LOG"
