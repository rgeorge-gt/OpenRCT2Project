# OpenRCT2 integrated RL — v0.6.0

**Primary experiment:** native four-year Crazy Castle, park management plus development. [Run guide and safe installation](docs/INTEGRATED_V060.md) · [Quarto research report draft](report/final_report.qmd).

**Important:** this release is a source overlay; never replace the entire project folder. The launcher saves new runs and a baseline copy in the sibling `OpenRCT2_Experiment_Data` directory. Close OpenRCT2, activate `.venv`, then run:

```bash
python scripts/install_finance_plugin.py --integrated --overwrite
caffeinate -i bash scripts/run_integrated_native.sh
```

92 action templates, 22 observations, revised magnitude reward, 1,024 ticks per decision, 4 Q episodes and 2,048 PPO training timesteps by default. The native game determines victory. Historical evidence is preserved under `report/evidence/`; no v0.6.0 game outcomes are included. 103 offline tests passed; live validation required. All documentation below is historical unless it agrees with the v0.6.0 guide.

---

# Integrated native-scenario experiment (v0.5.4)

**New primary experiment:** Crazy Castle native Year 4, combining park management and development. See [Integrated native run instructions](docs/INTEGRATED_NATIVE.md). New launcher: `bash scripts/run_integrated_native.sh`. Live acceleration/construction gate must pass before training. Original two-month benchmark is retained below.

**v0.5.4 transport hotfix:** fixes split UTF-8 characters at TCP receive boundaries in the pinned client without editing `.venv`. Resume the current interrupted run with the same settings. See [transport hotfix](docs/INTEGRATED_UTF8_HOTFIX.md).

**v0.5.3 path hotfix:** uses the corrected native path graph for standalone path extensions and removes rejected new paths using native actions. Resume the interrupted v0.5.2 run with the existing checkpoint; see [path hotfix and resume](docs/INTEGRATED_PATH_HOTFIX.md).

**v0.5.2 site-planner hotfix:** replaces the old park-entrance direction inference with a read-only graph using the native coordinate convention, reciprocal edges, path heights and owned entrance-side tiles. Surveys the full reachable path network and logs detailed site-rejection diagnostics. See [site planner notes](docs/INTEGRATED_SITE_PLANNER_HOTFIX.md). Acceleration and all 85 action templates remain unchanged.

**v0.5.1 hotfix:** replaces oversized full-ride bridge reads with validated compact ride snapshots and a local read-only live lookup, batches map reads, and stops on transport corruption. Reinstall the integrated telemetry plugin (`python scripts/install_finance_plugin.py --integrated --overwrite`) before starting a fresh run. See [hotfix notes](docs/INTEGRATED_JSON_HOTFIX.md).

---

# December 14, 2026 — full-run stability release

**Start here:** [Full-run stability guide](docs/FULL_RUN_STABILITY.md). This source release addresses the one-tick baseline reset failure in the prior run and preserves completed work after interruptions. It keeps your existing Mac environment, original baseline, scenario-priority reward and verified action catalog.

From the existing project, after merging the source archive (preserve `.venv/` and `.git/`) and closing GUI OpenRCT2:

```bash
bash scripts/run_full_scenario_priority.sh
```

This starts a complete two-month experiment, not a diagnostic. For a native four-year-duration attempt, use `MODE=scenario_4y bash scripts/run_full_scenario_priority.sh`. An interrupted run can be resumed with `RESUME_RUN=results/full_scenario_priority_<timestamp> bash scripts/run_full_scenario_priority.sh` using the same settings. Use `notebooks/04_full_rl_run.ipynb` for the equivalent notebook workflow. Do not run both at once.

**No new live game results are included.** Historical results below are retained, not evidence of this release's performance. The previous December 2 documentation describes earlier stages; the stability guide takes precedence for execution.

# Multi-Objective RL for OpenRCT2 Park Economics

**DSAN6650 final project — source revision 2026-12-14**  
**Environment:** actual OpenRCT2 0.5.6 on your Mac, OpenRCT2 bridge 1.8.0 / API 124, `pyrct2` 0.10.0, project-local Python 3.12 `.venv`.  
**Starting park:** the existing Crazy Castle saved baseline, `~/Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park` (not bundled).

## Research question and two modes

Can tabular Q-learning and masked PPO move Crazy Castle toward its **native guest-count and park-rating win conditions**, while maintaining guest happiness and controlling debt, compared with wait-only, random-legal and heuristic policies?

* **Primary: two-month, scenario-priority benchmark (`economic_2_month`).** A fixed **32,768-tick game horizon** (default full-run launcher: 64 decisions × 512 ticks). It now uses **scenario-weighted directional rewards**, emphasizing guest count and park rating, with happiness, debt-adjusted cash and operating-profit rate as secondary terms. The original finance-weighted reward remains an opt-in comparison. Short diagnostics require `--allow-short-smoke` and must not be reported as full two-month experiments.
* **Alternative: original four-year Crazy Castle native scenario (`scenario_4y`).** The same scenario-first reward can be used, with a large bonus for a **native** `scenario.status == 'completed'`. The research experiment does not claim a Crazy Castle victory when a shorter time budget elapses. A Year 1 start to end of Year 4 can take ~524,288 game ticks; confirm the saved date when running.

**No cheats:** all decisions are ordinary player-permitted gameplay actions. The simulation owns cash, guest happiness, guest counts, ride reliability, construction validation and official scenario outcomes.

## What's implemented in source and what's still experimental

| Component | Status |
| --- | --- |
| Gymnasium env with saved-game resets, exact tick stepping, native park/scenario/guest telemetry | Existing code retained; previously live diagnosed |
| Tabular Q-learning, masked PPO, wait/random/heuristic baselines | Present; must retrain for new catalog/observation shape |
| Read-only monthly operating contribution, staff/ride status exporter | **New**; requires live plugin verification before training |
| Staff dismissal | **New native-action controller**; disabled in main training catalog until live validated |
| Shop primary/secondary price changes + opening/closing existing stalls | **New native-action controller**; disabled until live validated |
| Park entrance price changes | Existing native action; scenario rules mask it in Crazy Castle |
| Ride open/test/close | Expanded status controls; per-ride validation required |
| Inspections, mechanic orders, paid ride renewal | New management action types; live validation required; no instant repair cheats |
| Connected flat-ride construction | Experimental existing planner retained; **not** promoted into economic RL |
| Two-month live run / improved PPO or Q-learning results | **Not yet demonstrated**; no fabricated results |

This is a complete replacement **source** archive containing the notebooks, source packages, old experiment records, test suite, configs and docs. It does **not** contain the Mac virtual environment, your `.git` metadata or actual game save, which should be preserved in place.

## Install replacement safely

1. **Back up** your current `OpenRCT2Project` folder (including hidden files), and keep the original Git repo and local `.venv`. Extract this archive elsewhere first, then copy its **source contents** into the existing local project. Do not delete `.git/`, `.venv/`, or your game saves. Existing project code files of the same name may be overwritten; see `docs/REPLACEMENT_CHANGELOG.md`.
2. From your existing project path on Mac:

   ```bash
   cd ~/Desktop/"DSAN Files"/6650/OpenRCT2Project
   # Only if your existing environment is missing dependencies:
   .venv/bin/python -m pip install -e '.[dev,rl]'
   # If you need to reinstall the read-only exporter, see step 3.
   ```

3. Close OpenRCT2 and install the read-only exporter:

   ```bash
   .venv/bin/python scripts/install_finance_plugin.py
   ```

   Review `docs/ECONOMIC_BENCHMARK.md` before changing plugins or running an agent. The `plugin.store.json` exporter is the **required experimental finance source**; if it is missing, stale or has invalid data, economic training stops instead of substituting fake profit.
4. Run the existing verified action catalog directly. No additional smoke runs or action-validation experiments are required to start this release. Close other OpenRCT2 processes first.

   ```bash
   bash scripts/run_full_scenario_priority.sh
   ```

   To attempt the original long native scenario objective:

   ```bash
   MODE=scenario_4y bash scripts/run_full_scenario_priority.sh
   ```

   See the stability guide for resuming a run and interpreting success. Training lengths are starting points, not claims of convergence. Seeds do not randomize the game-save starting state.

## Project layout

* `src/bridge`: narrow ride queries, timing, native park telemetry, finance-export reader.
* `src/gameplay`: action catalog, normal-action dispatcher, legal masks, existing experimental spatial construction planner.
* `src/env`: Gymnasium environment with both objective modes and validated masked actions.
* `src/rewards`: scenario shaping and new operating-profit / satisfaction reward.
* `src/agents`: Q-learning, MaskablePPO adapter and baseline policies.
* `config`: original action plans plus distinct economic-training, economic-validation, and four-year catalogs.
* `plugins`: read-only economic exporter JavaScript.
* `scripts`: offline checks, one-shot live validation, training/evaluation and construction tools.
* `notebooks`: five existing setup/integration/experiment/construction notebooks, retained from uploaded project. Some notebook exercises describe the earlier phase; use this README and benchmark guide as the current commands.
* `tests`: offline fake-game/controller/finance/reward/geometry tests.
* `results`: preserved prior diagnostics, **not** results from the revised environment.
* `docs/ECONOMIC_BENCHMARK.md`: source of truth for the new workflow and limitations; `docs/REPLACEMENT_CHANGELOG.md` records the exact changes and remaining risks.

## Research context

Campbell and Verbrugge, *Playing RollerCoaster Tycoon with Reinforcement Learning* (FDG 2025, [DOI](https://doi.org/10.1145/3723498.3723818), [rctrl](https://github.com/campbelljc/rctrl)) demonstrated scenario winning and spatial action masking in a custom OpenRCT2 fork, but simplified staffing and money. We reuse the **principles**, not their engine changes, bypassed construction checks or financing shortcuts. Dylan Ebert's [Neural RCT](https://github.com/dylanebert/neural_rct) is an example of enforcing valid sequences for coaster construction, not a ready economic RL model. Code uses the user's established `pyrct2` / bridge system rather than copying code from these research repos. Additional architecture references: [OpenRCT2](https://github.com/OpenRCT2/OpenRCT2), [pyrct2](https://github.com/MaukWM/pyrct2), [OpenRCT2 bridge](https://github.com/MaukWM/openrct2-bridge), [openrct2-mcp](https://github.com/BenDaSpur/openrct2-mcp).

**Evaluation integrity:** The last completed archived evaluation had one episode per policy and did not establish useful learning; none of the revised features are claimed to have succeeded in a new live experiment. Report observed operating contribution, satisfaction, rating, downtime and native win state separately from shaped reward. Full methodology and citations: `docs/ECONOMIC_BENCHMARK.md`, `docs/literature_review.md`, `docs/FULL_RL_RUN.md` (the latter documents the earlier phase).
