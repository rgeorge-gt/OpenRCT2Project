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
TICKS="${TICKS_PER_DECISION:-1024}"
[[ "$TICKS" =~ ^[0-9]+$ ]] && (( TICKS >= 512 && TICKS <= 4096 )) || { echo 'TICKS_PER_DECISION must be 512..4096'; exit 1; }
STEPS=$(( (524288 + TICKS - 1) / TICKS + 4 ))
RUN_DIR="${RESUME_RUN:-$DATA_ROOT/results/integrated_v1.1_$(date -u +%Y%m%dT%H%M%SZ)}"
extra=()
if [[ -n "${RESUME_RUN:-}" ]]; then
  [[ -f "$RUN_DIR/configuration.json" ]] || { echo 'Resume run configuration not found'; exit 1; }
  extra+=(--resume)
fi
[[ -z "${FINANCE_STORE:-}" ]] || extra+=(--finance-store "$FINANCE_STORE")
mkdir -p "$RUN_DIR"
echo 'Integrated native runner v1.1 (historical v0.6.0) (higher decision frequency and reward v2)'
echo "Protected experiment data: $DATA_ROOT"
echo "Run directory: $RUN_DIR"
set +e
PYTHONUNBUFFERED=1 "$PYTHON" scripts/full_rl_run.py --mode scenario_native --reward-scheme integrated_magnitude_v2 \
  --baseline "$BASELINE_COPY" --catalog config/actions_integrated_v2.json --steps "$STEPS" --ticks "$TICKS" \
  --q-episodes "${Q_EPISODES:-4}" --ppo-timesteps "${PPO_TIMESTEPS:-2048}" --ppo-rollout 128 --ppo-batch 64 \
  --eval-episodes "${EVAL_EPISODES:-1}" --min-native-tps "${MIN_NATIVE_TPS:-120}" --max-native-hours "${MAX_NATIVE_HOURS:-16}" \
  --seed "${SEED:-42}" --profile-resets --progress-every 16 --output "$RUN_DIR" ${extra[@]+"${extra[@]}"} 2>&1 | tee -a "$RUN_DIR/run.log"

RUN_EXIT=$?
set -e
if [[ -f "$RUN_DIR/configuration.json" ]]; then
  "$PYTHON" scripts/generate_report_artifacts.py "$RUN_DIR" || echo "Report generation failed; raw run artifacts are preserved."
fi
exit "$RUN_EXIT"
