#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${MODE:-economic_2_month}"
REWARD_SCHEME="${REWARD_SCHEME:-scenario_weighted_sign}"
if [[ "$MODE" == "scenario_4y" ]]; then
  STEPS="${STEPS:-512}"
  TICKS="${TICKS:-1024}"
else
  STEPS="${STEPS:-64}"
  TICKS="${TICKS:-512}"
fi
Q_EPISODES="${Q_EPISODES:-8}"
PPO_TIMESTEPS="${PPO_TIMESTEPS:-$((STEPS * Q_EPISODES))}"
PPO_ROLLOUT="${PPO_ROLLOUT:-64}"
PPO_BATCH="${PPO_BATCH:-64}"
EVAL_EPISODES="${EVAL_EPISODES:-2}"
CATALOG="${CATALOG:-config/actions_training_verified.json}"
SEED="${SEED:-42}"
RESET_TICK_TOLERANCE="${RESET_TICK_TOLERANCE:-32}"
PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  printf 'Python not found: %s. Reuse your original .venv or install with Python 3.12 (see README).\n' "$PYTHON" >&2
  exit 1
fi
# Check PPO before spending time on Q training.
if [[ "$PPO_TIMESTEPS" != "0" ]]; then
  "$PYTHON" -c 'import gymnasium, pyrct2, stable_baselines3, sb3_contrib' || {
    printf 'Install dependencies: .venv/bin/python -m pip install -e ".[dev,rl]"\n' >&2
    exit 1
  }
fi
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="${RESUME_RUN:-results/full_scenario_priority_v1.0_${RUN_ID}}"
extra=()
if [[ -n "${RESUME_RUN:-}" ]]; then
  extra+=(--resume)
fi
if [[ -n "${BASELINE:-}" ]]; then
  extra+=(--baseline "$BASELINE")
fi
if [[ -n "${FINANCE_STORE:-}" ]]; then
  extra+=(--finance-store "$FINANCE_STORE")
fi
mkdir -p "$RUN_DIR"
printf 'v1.0 two-month benchmark / legacy scenario runner\nRun directory: %s\n' "$RUN_DIR"
PYTHONUNBUFFERED=1 "$PYTHON" scripts/full_rl_run.py \
    --mode "$MODE" \
    --reward-scheme "$REWARD_SCHEME" \
    --reward-config config/scenario_reward_weights.json \
    --catalog "$CATALOG" \
    --steps "$STEPS" --ticks "$TICKS" \
    --q-episodes "$Q_EPISODES" \
    --ppo-timesteps "$PPO_TIMESTEPS" \
    --ppo-rollout "$PPO_ROLLOUT" --ppo-batch "$PPO_BATCH" \
    --eval-episodes "$EVAL_EPISODES" \
    --seed "$SEED" --progress-every 8 --profile-resets \
    --reset-tick-tolerance "$RESET_TICK_TOLERANCE" \
    --output "$RUN_DIR" ${extra[@]+"${extra[@]}"} 2>&1 | tee -a "$RUN_DIR/run.log"
printf '\nTraining and evaluation artifacts: %s\n' "$RUN_DIR"
