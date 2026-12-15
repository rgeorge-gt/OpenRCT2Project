# v0.7.0: debt-focused experimental extension

Overlay only; retain `.venv`, `.git`, `.gitignore`, and external experiment data. Close OpenRCT2 before launch. The plugin and action catalog are unchanged. The v0.6.0 run is complete and must not be resumed with this source fingerprint.

```bash
caffeinate -i bash scripts/run_debt_native.sh
```

The default `deadline` profile retains all 92 action templates, all 22 observations, both RL algorithms, six policy evaluations and the native Year 4 deadline. It uses 4,096 ticks/decision, 2 Q episodes, 256 PPO timesteps, rollout 64/batch 32. Approximately 122 decisions per full native episode, 500 training and 732 evaluation decisions. The v0.6.0 training budget was 3,976 decisions. This is a lower-frequency, lower-budget follow-up, not an identical controlled reward-only ablation. Seed 42 and evaluation seed 1042 remain unchanged. Same starting save; no statistical independence assumed.

Observed v0.6.0 per-decision mean non-advance training time ~3.30 seconds; stock engine baseline ~292.5 ticks/second. Expected 5.5 hours under that rate and 1s evaluation overhead per decision, including an allowance for preflight. Actual runtime varies; slower simulation can prevent completion. Preflight rejects projected runs exceeding six hours. A cooperative wall-time guard stops before the next decision/reset with three minutes reserved for cleanup and report generation. It is not a hard kill or a guarantee against a hung bridge/long native call; in-progress episode/rollout is not a completed result. Existing committed checkpoints and completed evaluations are retained. At the deadline, do not restart a new run before submission. External output is `../OpenRCT2_Experiment_Data/results/integrated_v070_*`.

The full-budget profile can be used after submission or on a validated faster engine:

```bash
RUN_PROFILE=full caffeinate -i bash scripts/run_debt_native.sh
```

This defaults to 16 hours and preserves v0.6.0 training budgets and decision interval. To resume an interrupted v0.7.0 run, use the same profile/settings and `RESUME_RUN='/absolute/path/to/run'`; the clock budget starts anew. The exact source/config fingerprint is enforced. Never resume v0.6.0 with v0.7.0.

## Reward

Retain v2 except debt-adjusted cash weight 12→40, operating profit 12→40, liquidity reserve penalty 8→4. Add net observed new borrowing penalty 50, repayment reward 25, excess outstanding debt time penalty 20 per native month (16,384 ticks). Debt scale is max(initial loan,100,000 raw units). Excess debt is measured relative to the validated starting loan. Borrowing is legal and not prohibited. The immediate borrowing/repayment coefficients are asymmetric to discourage cycles; all penalties are measured from native snapshots. Native win/loss remains ±1,000. No added indiscriminate wait penalty: avoid incentivizing meaningless actions. Discount factor is 0.9975^(ticks/1024) to preserve the previous per-tick discount scale. Q exploration schedule, policy definitions and game mechanics remain unchanged; PPO rollout size and evaluation ordering differ in deadline mode. Wait, Q, PPO are evaluated first so that the core comparison is available earlier if interrupted.

## Retrospective scoring

```bash
python scripts/rescore_debt_reward.py '/path/to/completed/v060/run' --output /tmp/v3_scores.csv
```

This scores existing evaluation transitions under the v3 objective, preserving the old error penalty. It does not train or evaluate a new policy. The uploaded v0.6.0 run yields Q-learning -1845.17, PPO -1914.64, wait -1942.90, random -2059.61, profit heuristic -2081.89, development heuristic -3313.58. These rankings are descriptive, one evaluation per policy. No live v3 performance claims.

## Validation

28 focused offline tests passed (reward, Q-learning, finance, transport and budget guard), Python compilation and shell syntax. Full RL dependencies and a live macOS engine are unavailable in the authoring environment. No live v3 validation, fast engine speedup or identical-quality guarantee. The fast-engine build is not necessary for the deadline profile; do not spend deadline time compiling it.
