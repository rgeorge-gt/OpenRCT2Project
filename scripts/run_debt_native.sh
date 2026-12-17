#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
[[ -x "$PYTHON" ]] || { echo 'Reuse the project .venv or install the RL dependencies first.'; exit 1; }
"$PYTHON" -c 'import gymnasium, pyrct2, stable_baselines3, sb3_contrib'
# Prefer the separately compiled headless executable when present. Stock speed
# control is also attempted but the runner refuses to train below its speed gate.
if [[ -z "${OPENRCT2_RL_FAST_BINARY:-}" && -x "$PWD/.fast-engine/openrct2-fast" ]]; then
  export OPENRCT2_RL_FAST_BINARY="$PWD/.fast-engine/openrct2-fast"
fi
if [[ -n "${OPENRCT2_RL_FAST_BINARY:-}" ]]; then
  [[ -x "$OPENRCT2_RL_FAST_BINARY" ]] || { echo 'Fast engine executable missing'; exit 1; }
  echo "Headless fast scheduler: $OPENRCT2_RL_FAST_BINARY"
else
  echo 'Stock OpenRCT2 accelerated-speed route; preflight must verify acceleration.'
fi
# Keep baseline, results, checkpoints and logs OUTSIDE replaceable source.
DATA_ROOT="${EXPERIMENT_DATA_ROOT:-$PWD/../OpenRCT2_Experiment_Data}"
mkdir -p "$DATA_ROOT/results" "$DATA_ROOT/baseline_saves" "$DATA_ROOT/archived_runs"
DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"
BASELINE_SOURCE="${BASELINE:-$HOME/Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park}"
BASELINE_COPY="$DATA_ROOT/baseline_saves/RL_Economic_Baseline.park"
if [[ ! -f "$BASELINE_COPY" ]]; then
  [[ -f "$BASELINE_SOURCE" ]] || { echo "Baseline missing: $BASELINE_SOURCE"; exit 1; }
  cp -p "$BASELINE_SOURCE" "$BASELINE_COPY.tmp"
  mv "$BASELINE_COPY.tmp" "$BASELINE_COPY"
fi
if [[ -n "${BASELINE:-}" ]] && ! cmp -s "$BASELINE_SOURCE" "$BASELINE_COPY"; then
  echo 'Explicit baseline differs from protected baseline. Choose a new EXPERIMENT_DATA_ROOT.'; exit 1
fi
# Deadline profile: full native episodes and all six policies, reduced decision/training budget.
# Full profile retains v1.1 (historical v0.6.0) decision frequency and training budget, not a six-hour promise.
PROFILE="${RUN_PROFILE:-deadline}"
case "$PROFILE" in
  deadline) DEFAULT_TICKS=4096; DEFAULT_Q=2; DEFAULT_PPO=256; DEFAULT_ROLLOUT=64; DEFAULT_BATCH=32; DEFAULT_HOURS=6 ;;
  full) DEFAULT_TICKS=1024; DEFAULT_Q=4; DEFAULT_PPO=2048; DEFAULT_ROLLOUT=128; DEFAULT_BATCH=64; DEFAULT_HOURS=16 ;;
  *) echo 'RUN_PROFILE must be deadline or full'; exit 1 ;;
esac
BUDGET="${RUN_BUDGET_HOURS:-$DEFAULT_HOURS}"
[[ "$BUDGET" =~ ^[1-9][0-9]*$ ]] || { echo 'RUN_BUDGET_HOURS must be a positive whole number'; exit 1; }
export OPENRCT2_RL_DEADLINE_EPOCH=$(( $(date +%s) + BUDGET * 3600 ))
TICKS="${TICKS_PER_DECISION:-$DEFAULT_TICKS}"
[[ "$TICKS" =~ ^[0-9]+$ ]] && (( TICKS >= 512 && TICKS <= 4096 )) || { echo 'TICKS_PER_DECISION must be 512..4096'; exit 1; }
STEPS=$(( (524288 + TICKS - 1) / TICKS + 4 ))
RUN_DIR="${RESUME_RUN:-$DATA_ROOT/results/integrated_v1.2_$(date -u +%Y%m%dT%H%M%SZ)}"
extra=()
if [[ -n "${RESUME_RUN:-}" ]]; then
  [[ -f "$RUN_DIR/configuration.json" ]] || { echo 'Resume run configuration not found'; exit 1; }
  extra+=(--resume)
fi
[[ -z "${FINANCE_STORE:-}" ]] || extra+=(--finance-store "$FINANCE_STORE")
mkdir -p "$RUN_DIR"
echo 'Integrated native runner v1.2 (historical v0.7.0) (debt-focused reward v3)'
echo "Protected experiment data: $DATA_ROOT"
echo "Run directory: $RUN_DIR"
echo "Profile: $PROFILE; wall-clock budget $BUDGET h (cooperative stop before deadline)"
set +e
PYTHONUNBUFFERED=1 "$PYTHON" scripts/full_rl_run.py --mode scenario_native --reward-scheme integrated_magnitude_v3 \
  --baseline "$BASELINE_COPY" --catalog config/actions_integrated_v2.json --steps "$STEPS" --ticks "$TICKS" \
  --q-episodes "${Q_EPISODES:-$DEFAULT_Q}" --ppo-timesteps "${PPO_TIMESTEPS:-$DEFAULT_PPO}" --ppo-rollout "${PPO_ROLLOUT:-$DEFAULT_ROLLOUT}" --ppo-batch "${PPO_BATCH:-$DEFAULT_BATCH}" \
  --eval-episodes "${EVAL_EPISODES:-1}" --min-native-tps "${MIN_NATIVE_TPS:-120}" --max-native-hours "${MAX_NATIVE_HOURS:-$BUDGET}" \
  --seed "${SEED:-42}" --profile-resets --progress-every 16 --output "$RUN_DIR" ${extra[@]+"${extra[@]}"} 2>&1 | tee -a "$RUN_DIR/run.log"

RUN_EXIT=$?
set -e
if [[ -f "$RUN_DIR/configuration.json" ]]; then
  "$PYTHON" scripts/generate_report_artifacts.py "$RUN_DIR" || echo "Report generation failed; raw run artifacts are preserved."
fi
exit "$RUN_EXIT"
