# v0.8.0: strategic learning and computational efficiency

## Run after v0.7.0 finishes

Overlay this complete source repair into your existing repository (never replace the project or external data directory). Reuse the existing `.venv`. Close every OpenRCT2 process before running the live preflight. Do not update files or compile during the current benchmark. The package includes no new save, proprietary assets, environment or previous run outputs.

```bash
cd ~/Desktop/"DSAN Files"/6650/OpenRCT2Project
unzip -o ~/Downloads/OpenRCT2_v080_Strategic_Learning_Complete.zip -d "$PWD"
source .venv/bin/activate
```

### 1. Build the pinned local fast engine

Requires working macOS Xcode Command Line Tools, CMake >= 3.24, internet access for OpenRCT2 v0.5.6 and upstream dependencies, and sufficient disk space. If `cmake` is missing and Homebrew is installed, `brew install cmake`; if `xcode-select -p` fails, use `xcode-select --install` and finish that installation. Build with:

```bash
caffeinate -i bash scripts/build_fast_engine.sh
```

The script clones official OpenRCT2 v0.5.6, applies a narrowly scoped scheduler patch, compiles Release with scripting enabled and creates `.fast-engine-v080/openrct2-fast`. The app you already installed is not overwritten. Build duration and success are unknown on the Mac. The build tree is excluded locally via `.git/info/exclude`; also keep it out of GitHub. The existing bridge/telemetry plugin and legitimate player actions remain unchanged. No custom coaster construction. The native game engine controls the calendar and scenario status.

The scheduler targets 1,000 native ticks/sec at game speed 1 by executing existing `Tick()` in bounded batches. It never jumps the clock or skips simulation updates. Actual throughput depends on the CPU, scripting and park complexity. Default fast preflight requires at least 900 measured ticks/sec, records the 1,000 target, and rejects excessive projected runtime. A separate stock-versus-fast fidelity gate compares exact tick-aligned cash, debt, guests, rating, happiness, rides, maintenance, staff and ledger after the same short action sequence. This is a regression check, not proof of long-horizon equivalence. Planner equivalence is also tested on a paused native map. A failed gate prevents training; inspect `integrated_preflight.json` rather than disabling it.

Reference source: https://github.com/OpenRCT2/OpenRCT2/blob/v0.5.6/src/openrct2/Context.cpp and https://github.com/OpenRCT2/OpenRCT2/blob/v0.5.6/CMakeLists.txt (GPL-3.0 project; this package distributes only the patch script, not a modified binary).

### 2. Start the benchmark

```bash
caffeinate -i bash scripts/run_strategic_native.sh
```

The default replay source is the completed external v0.6.0 run `../OpenRCT2_Experiment_Data/results/integrated_v060_20261215T063435Z`. If moved, set `REPLAY_DIR` to the actual extracted directory. Replay checks both baseline and catalog SHA-256, reward version and 1,024-tick decision interval. It uses training logs only. The v0.7.0 4,096-tick transitions are deliberately excluded: aggregating them into 1,024-tick steps would invent intermediate actions/states.

If the native build or fidelity gate fails, use stock explicitly only if time permits. This is **not** the 1,000-tps experiment and may take substantially longer. The budget is a cooperative stop, not a hard limit. Example, when a ten-hour window is actually available:

```bash
ALLOW_STOCK=1 RUN_BUDGET_HOURS=10 caffeinate -i bash scripts/run_strategic_native.sh
```

Optionally skip the extra DQN evaluation to prioritize deadline: `ENABLE_DQN=0 caffeinate -i bash scripts/run_strategic_native.sh`. This retains all six original policies plus the strategic heuristic. Do not reduce the 1,024-tick interval or change reward coefficients to make a deadline claim. The launcher supports `RUN_BUDGET_HOURS`, `Q_EPISODES` (full native episodes), `PPO_TIMESTEPS` (multiple of rollout), `REPLAY_PASSES`, and `ENABLE_DQN`; changing the budget is documented. v0.8.0 starts a fresh run; interrupted artifacts remain available, but automatic resume is intentionally unsupported for the new training flow.

## Method

- Reward: byte-identical `src/rewards/integrated.py` from v0.7.0. Debt weights 40 debt-adjusted cash, 40 operating profit, 50 borrowing, 25 repayment and 20 excess-debt time. No new inactivity penalty.
- 92 action templates and 22 observation variables. No custom track or premade coaster placement. All native legality checks retained. No direct outcome manipulation.
- 1,024 ticks per decision, official Year 4 deadline. Each Q and PPO curriculum starts from protected baseline; stages at 32,768, 131,072, 262,144 elapsed ticks. Curriculum endings are truncations, not native losses; no terminal failure bonus is invented, and Q bootstraps through the actual terminal observation. PPO uses SB3 time-limit bootstrapping. All evaluations are full native scenarios.
- Offline archive: 3,976 committed training records; 3,588 consecutive usable transitions. Excluded first/boundary/invalid records, failures, and transitions lacking an observed successful next action. The old archive lacks before-state and full legality masks; the preceding observation supplies the before-state, and the next recorded successful action supplies a singleton supported bootstrap mask (a SARSA-like behavior-supported backup, not unrestricted offline Q-learning). Recompute v2 components under unchanged v3, retain action-error residual, discount by observed elapsed ticks. Four shuffled passes = 14,352 updates. Container audit did not possess baseline save bytes; live loader checks hash. No held-out v0.6 evaluation records reused.
- Tabular Q: explicit outstanding debt bins, less redundant discretization, supported legal action selection; random legal fallback for unseen states (logged), not heuristic assistance in evaluation. Training uses a decaying candidate heuristic mixture plus random legal family sampling and learned decisions. Every legal family retains nonzero exploration probability, with lower emphasis on destructive actions. After a 32-decision stabilization probe, failure caps heuristic guidance at 20% and skips PPO supervised initialization. Passing means only a short local check, not expert certification.
- PPO: optional supervised initialization from successful heuristic-guided Q decisions if probe passes; balance wait/non-wait labels. Fresh on-policy rollouts only, entropy coefficient 0.02. Evaluation deterministic and logs wait probability/entropy to diagnose collapse.
- Masked Double DQN extension: small 22→128→128→92 neural model, conservative output regularizer, replay of historical and successful live Q transitions. Full observed legal masks for live targets, singleton historical next-action masks, 1,000 gradient updates. No additional live training episodes. Separate learned-only evaluation. This is an exploratory algorithm extension, not a controlled comparison of identical training budgets.
- Optimization: larger exhaustive map requests (16 instead of 8 tiles per side), complete UTF-8 NDJSON frames with larger read buffer, cached immutable surface/path properties, branch pruning only for strictly worse route lower bound, exact local bitmap signatures for flat-ride geometry reuse. Still re-survey native map on development and month boundaries; changes in geometry/connection invalidate dependent cached candidate routes. No observation sampling or action removal. Preflight compares reference and cached plans on identical paused state.

## Budget and artifacts

Defaults: 3 Q curriculum stages + 2 full Q episodes; 1,024 PPO training timesteps (includes curriculum); 1,000 DQN gradient updates; 8 full evaluations (Wait, Q, PPO, strategic heuristic, DQN, random legal, original profit and development heuristics), one each. Historical reuse increases optimization updates without adding native game ticks. Target 6 hours after build; runtime projection uses measured native speed and historical conservative overhead, includes all evaluations and curriculum. Not guaranteed. Evaluation order prioritizes learned policies and strategic baseline. Both older v0.6/v0.7 runs preserved. Results saved at external `results/integrated_v080_TIMESTAMP`.

Important files: `offline_replay.json`, `q_offline_policy.npz`, `strategic_heuristic_probe.json`, `q_training.json`, `q_policy.npz`, `ppo_warmstart.json`, `ppo_policy.zip`, `dqn_training.json`, `dqn_policy.pt`, `training_steps.jsonl`, `evaluation.csv`, `evaluation_steps.csv`, `evaluation_checkpoint.json`, `integrated_preflight.json`, `run_status.json`, and `report_artifacts/`. Checkpoints saved after completed phases/episodes; interrupted runs are not full experiments. PPO wait probability, entropy and Q fallback are recorded in evaluation trace. Native results remain unknown until run locally. Historical archive audit is included in `docs/v060_offline_audit.json`.

The experimental changes affect learning architecture, observation discretization and training budget as well as runtime. Comparisons are exploratory, not a reward-only causal ablation. One evaluation from a shared save does not establish independence. Offline DQN training loss does not establish native game competence.
