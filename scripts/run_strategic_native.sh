#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
[[ -x "$PYTHON" ]] || { echo 'Reuse the project .venv or install the RL dependencies first.'; exit 1; }
"$PYTHON" -c 'import gymnasium, pyrct2, stable_baselines3, sb3_contrib'
# The default is a 1,000-tps target, not an assumed measured speed.
# A stock fallback must be explicitly requested; it is a different experiment.
if [[ "${ALLOW_STOCK:-0}" == 1 ]]; then
  unset OPENRCT2_RL_FAST_BINARY
  MIN_TPS=120
  echo 'EXPLICIT STOCK FALLBACK: target 1,000 ticks/s not achieved/required for this run.'
else
  export OPENRCT2_RL_FAST_BINARY="${OPENRCT2_RL_FAST_BINARY:-$PWD/.fast-engine-v080/openrct2-fast}"
  [[ -x "$OPENRCT2_RL_FAST_BINARY" ]] || { echo 'Fast engine missing. Run bash scripts/build_fast_engine.sh after all other experiments finish.'; exit 1; }
  MIN_TPS=900
  echo 'Fast native scheduler target: 1,000 ticks/sec (minimum measured preflight: 900).'
fi
export OPENRCT2_RL_GEOMETRY_CACHE=1
export OPENRCT2_RL_TILE_BATCH=16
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
# Fixed 1024-tick decision interval. Curriculum is additional to full Q episodes.
# PPO counts curriculum and full-native rollout steps in its on-policy budget.
BUDGET="${RUN_BUDGET_HOURS:-6}"
[[ "$BUDGET" =~ ^[1-9][0-9]*$ ]] || { echo 'RUN_BUDGET_HOURS must be a positive whole number'; exit 1; }
export OPENRCT2_RL_DEADLINE_EPOCH=$(( $(date +%s) + BUDGET * 3600 ))
TICKS=1024
STEPS=516
RUN_DIR="$DATA_ROOT/results/integrated_v1.3_$(date -u +%Y%m%dT%H%M%SZ)"
REPLAY_DIR="${REPLAY_DIR:-$DATA_ROOT/results/integrated_v060_20261215T063435Z}"
[[ -f "$REPLAY_DIR/training_steps.jsonl" ]] || { echo "Missing training archive: $REPLAY_DIR"; exit 1; }
extra=(--strategic-v080 --replay-dir "$REPLAY_DIR" --replay-passes "${REPLAY_PASSES:-4}")
if [[ "${ENABLE_DQN:-1}" == 1 ]]; then extra+=(--masked-dqn --dqn-updates "${DQN_UPDATES:-1000}"); fi
[[ -z "${FINANCE_STORE:-}" ]] || extra+=(--finance-store "$FINANCE_STORE")
mkdir -p "$RUN_DIR"
echo 'Integrated native runner v1.3 (historical v0.8.0) (unchanged debt-focused reward v3; guided curriculum and replay)'
echo "Protected experiment data: $DATA_ROOT"
echo "Run directory: $RUN_DIR"
echo "Profile: strategic; wall-clock budget $BUDGET h (cooperative stop before deadline)"
set +e
PYTHONUNBUFFERED=1 "$PYTHON" scripts/full_rl_run.py --mode scenario_native --reward-scheme integrated_magnitude_v3 \
  --baseline "$BASELINE_COPY" --catalog config/actions_integrated_v2.json --steps "$STEPS" --ticks "$TICKS" \
  --q-episodes "${Q_EPISODES:-2}" --ppo-timesteps "${PPO_TIMESTEPS:-1024}" --ppo-rollout "${PPO_ROLLOUT:-128}" --ppo-batch "${PPO_BATCH:-64}" \
  --eval-episodes "${EVAL_EPISODES:-1}" --min-native-tps "${MIN_NATIVE_TPS:-$MIN_TPS}" --max-native-hours "${MAX_NATIVE_HOURS:-$BUDGET}" \
  --seed "${SEED:-42}" --profile-resets --progress-every 16 --output "$RUN_DIR" ${extra[@]+"${extra[@]}"} 2>&1 | tee -a "$RUN_DIR/run.log"

RUN_EXIT=$?
set -e
if [[ -f "$RUN_DIR/configuration.json" ]]; then
  "$PYTHON" scripts/generate_report_artifacts.py "$RUN_DIR" || echo "Report generation failed; raw run artifacts are preserved."
fi
exit "$RUN_EXIT"
