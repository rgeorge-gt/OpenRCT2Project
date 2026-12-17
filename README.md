# Multi-Objective Reinforcement Learning for Park Management and Development in OpenRCT2

**Robert George · Georgetown University · DSAN 6650 · Fall 2026**  

This project investigates whether reinforcement learning can operate and develop a theme park in OpenRCT2, improve its economic performance, and meet a native scenario objective. It uses the existing game's simulation and legal player actions rather than a simplified replica or direct editing of park outcomes. The video game industry motivation is to understand how automated agents can expose economic trade-offs and weaknesses in game behavior, including whether a reward function incentivizes strategies that actually support the game's objectives.

## Research highlights

The Crazy Castle baseline contains 132 guests, a park rating of 817, 7,225 raw cash units and a bank loan of 100,000 raw units. The native scenario calls for 1,500 guests and a rating of at least 600 at the four-year deadline.

- In the initial two-month benchmark, Q-learning achieved the highest mean shaped reward (84.80) but lost 1,819.5 raw operating-profit units on average. The profit heuristic and masked PPO produced positive operating profit.
- The first three full-scenario experiments failed to achieve native victories. Debt-sensitive rewards and guided exploration alone did not solve weak long-horizon operational behavior.
- A diagnostic growth heuristic reached 824 guests before park rating collapsed. This motivated guest-level diagnostics and correction of staff cleaning orders.
- The final guest-aware hierarchical Double DQN's second greedy evaluation reached **1,522 guests at a rating of 930**. At the deadline it retained 1,457 guests, rating 929 and cumulative operating profit of 69,061 raw units. It was 43 guests short of the native target. **No native victory was recorded.** Every final-stage episode ended with a bank loan of 280,000 raw units.

![Monthly attendance and ratings for the growth diagnostic, teacher and greedy evaluations](figures/full_scenario_comparison.png)

These are exploratory, compute-constrained experiments, not an independent multi-seed comparison. The final controller combines learned strategic decisions and scripted operational rules; improvement cannot be attributed to Double DQN alone.

## Experiment history

The manuscript uses retrospective version numbering. Older output names and checkpoint schemas remain unchanged to protect provenance.

| Manuscript | Historical label | Main change | Native wins |
|---|---|---|---:|
| v1.0 | Initial two-month test | Economic optimization; tabular Q-learning, MaskablePPO, baselines | Not a native completion test |
| v1.1 | v0.6.0 | Full four-year scenario, magnitude reward v2, 92 action templates | 0/6 evaluations |
| v1.2 | v0.7.0 | Debt-focused reward v3; deadline-oriented run | 0/6 evaluations |
| v1.3 | v0.8.0 | Guided exploration, curriculum, compatible offline Q replay and planner caching | 0/8 evaluations |
| v1.4 | v0.9.0 | Guest-need telemetry, corrected staff orders, teacher demonstrations and hierarchical Double DQN | 0/5 full episodes |

The first experiment preceded the first Git push.

## Implementation

The environment translates a masked discrete action selection into legal OpenRCT2 commands. Each episode starts from a protected baseline save and keeps one headless process alive throughout its decisions. Observations summarize park finances, attendance, rating, attractions and operational state. The final implementation adds guest needs and complaint telemetry to distinguish potential causes of dissatisfaction.
The integrated action catalog contains 92 templates covering pricing, staffing, maintenance, loans and research, marketing, construction and demolition of supported flat rides and stalls, and path and scenery management. A template is usable only when appropriate under the current state and legality checks; 92 does not mean 92 valid actions at every step. Custom track design is outside the scope of the experiments. Construction uses supported predefined ride/stall plans; game costs and refunds are real native actions.
The v1.4 policy chooses a strategic mode every four decisions (nominally 4,096 native ticks). A guest-aware controller selects individual legal actions, with operational safeguards. The Double DQN learns from teacher demonstrations, online experience and replay. The engine, not the reward or a retrospective threshold calculation, decides native success.

## Optional: run the native experiment

Native experiments are macOS-oriented and substantially slower than figure reproduction. The completed v1.4 run used the stock engine; a 1,000 ticks/s fast-engine target was not achieved.
Prerequisites: Python 3.12, a working OpenRCT2 installation with legitimate game assets, the compatible OpenRCT2 bridge and Python client, and the original protected baseline save. The observed installation used OpenRCT2 0.5.6, pyrct2 0.10.0, and reported bridge API v124 versus client-generated v111. This mismatch produced a warning in completed experiments and is a reproducibility limitation, not a statement that all actions were validated.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/install_finance_plugin.py --integrated --overwrite
```
Close all OpenRCT2 instances.

```bash
PYTHONPATH="$PWD/src" RUN_BUDGET_HOURS=4 caffeinate -i bash scripts/run_guest_aware.sh
```

This command conducts a new experiment, not report reproduction. The completed run used a four-hour cooperative budget; actual execution time varies. The guide documents the historical runners, output formats and exact saved configuration. Raw experiment outputs are written to the adjacent `OpenRCT2_Experiment_Data/results/` directory by default for the integrated runs; they are not committed with the code.

## Repository structure

| Path | Purpose |
|---|---|
| `src/agents/` | Q-learning, PPO, heuristic and hierarchical DQN policies, replay and run artifacts |
| `src/env/` | Native Gymnasium environment and guest-aware extension |
| `src/bridge/` | Transport, accelerated stepping, telemetry and finance adapters |
| `src/gameplay/` | Action catalogs, mask, action execution and construction planning |
| `src/rewards/` | Economic and scenario reward implementations |
| `config/` | Versioned action catalogs and reward parameters |
| `plugins/` | Read-only economic and integrated telemetry plugins |
| `scripts/` | Experiment launchers, validation and analysis entry points |
| `tests/` | Existing offline regression and mock integration tests |
| `notebooks/` | Historical development and exploratory notebooks |

## Testing and limitations

```bash
source .venv/bin/activate
PYTHONPATH="$PWD/src" python -m pytest -q
# Optional JavaScript telemetry mock (requires Node.js).
node tests/mock_compact_reader.js
```

Results are limited by the available runtime on a MacBook Air, a restricted construction catalog, a single starting scenario, few episodes and different training allocations across versions. The final improvements coincide with both a change in observation quality and a change in policy architecture, so they are not a controlled ablation. In particular, high cumulative operating profit does not establish financial sustainability when loan balances remain elevated. Native success requires the engine's terminal victory status rather than just crossing numerical thresholds during play.

## Data and attribution

The game engine and bridge are external dependencies. See [OpenRCT2](https://github.com/OpenRCT2/OpenRCT2) and the [pyrct2 Python client](https://github.com/MaukWM/pyrct2). This repository contains project code and derived research evidence, not the underlying proprietary game files. The report bibliography credits the sources used in the submitted manuscript. No new experiment or Git history rewrite is required to reproduce the supplied figures.
