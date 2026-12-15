# Literature Review and Open-Source Reuse Register

**Project:** Multi-Objective Reinforcement Learning for Economic Optimization in OpenRCT2  
**Review date:** 2026-11-30  
**Experimental platform:** OpenRCT2 0.5.6 (82b3097), `openrct2-bridge` 1.8.0 (runtime API 124), `pyrct2` 0.10.0 (generated against API 111), Python 3.12 on Apple Silicon  
**Scope:** Existing approaches to controlling RollerCoaster Tycoon through Python, accessing authoritative scenario results, measuring guest and financial outcomes, and evaluating reinforcement-learning policies.

> **Provenance convention.** *In use* means a third-party package, engine, or API is already part of the working project, based on the development record; it does **not** mean its source was copied into this repository. *Locally adapted* means project-specific wrapper code was written around the existing API. *Candidate* means reviewed but not yet incorporated. Nothing marked candidate should be described in the final report as implemented. This register is documentation, not a substitute for legally required license and copyright notices where source is redistributed.

## 1. Research framing

The project studies whether a shallow tabular Q-learning method and a deep PPO policy can satisfy an OpenRCT2 scenario's **original victory condition**, then achieve stronger economic and guest-experience outcomes than non-learning baselines. These are three distinct concepts:

1. **Training reward:** a shaped numeric signal to help learning; its cumulative value is not a success certificate.
2. **Scenario success:** an authoritative outcome from the game's scenario state. Count `completed` as success, `failed` as failure, and `inProgress` as unfinished. Treat time-limit exhaustion separately, and do not equate hitting a numerical threshold mid-scenario with winning.
3. **Beyond-objective performance:** at a consistent evaluation horizon, compare operating financial outcomes, ride-ticket income where the scenario requires it, average happiness, unhappy-guest share, attendance, and rating. Report these outcomes alongside scenario completion rate, not instead of it.

**Initial Scenario:** Crazy Castle, where the guest/rating objective is the minimum requirement. **Future Scenario Example:** Dusty Greens, whose monthly ride-ticket-income objective calls for a different measure. In both cases, inspect the loaded park's actual `scenario.objective` rather than assuming that a manually specified goal matches the save.

## 2. Directly reusable scenario-status implementation — priority finding

### 2.1 `pyrct2`: generated scenario endpoints

The generated Python client defines the following methods in [`pyrct2/_generated/state.py`](https://raw.githubusercontent.com/MaukWM/pyrct2/main/pyrct2/_generated/state.py):

- `game.state.scenario()` → typed `Scenario` with `name`, `objective`, `status`, etc.
- `game.state.scenario_status()` → reads the precise bridge endpoint **`scenario.status`** and returns a string.
- `game.state.scenario_objective()` → reads **`scenario.objective`**, returning a typed `ScenarioObjective`.
- `game.state.scenario_name()` → reads **`scenario.name`**.

The generated `ScenarioObjective` includes `type`, `guests`, `year`, `parkValue`, and `monthlyIncome` fields. See lines near the generated class declarations and `StateProxy` methods in the linked source.

**Practical reuse:** first test the generated scalar status getter, since it does not invoke the problematic ride Pydantic model. For the lowest-dependency diagnostic, use the existing raw bridge instead:

```python
with RCT2.launch(str(BASELINE), headless=True, start_paused=True) as game:
    for endpoint in ("scenario.name", "scenario.status", "scenario.objective"):
        response = game.execute(endpoint)
        print(endpoint, response)
```

**Status:** Existing upstream implementation inspected; direct use in our project is **candidate pending this read-only local test**. No new JavaScript plugin or scenario-completion algorithm is currently needed.

### 2.2 `pyrct2-agent`: proven termination-check pattern, with an important correction

The existing agent loop in [`src/pyrct2_agent/agent.py`](https://raw.githubusercontent.com/MaukWM/pyrct2-agent/main/src/pyrct2_agent/agent.py) uses:

```python
if game.state.scenario_status() != "inProgress":
    outcome = Outcome.SCENARIO_COMPLETE
```

This demonstrates that another project uses the existing status accessor in its action loop. **For this research, the condition is insufficient:** it groups both `completed` and `failed` under a common outcome. Our environment must instead use an exact comparison (`status == "completed"`) for wins, handle `failed` separately, and truncate when the experiment's time/action budget expires.

**Practical reuse:** adapt the status-checking *pattern*, not the LLM agent or its action loop. Its `Agent.run()` also invokes a build-in-pause cheat; that is inconsistent with this project's restriction against gameplay cheats, so do not reuse that portion.

**Status:** Source inspected; **design adaptation proposed, not yet integrated**.

### 2.3 Official OpenRCT2 0.5.6 scripting API

The version-matched [OpenRCT2 `openrct2.d.ts`](https://raw.githubusercontent.com/OpenRCT2/OpenRCT2/v0.5.6/distribution/scripting/openrct2.d.ts) defines the official `Scenario` and `ScenarioObjective` structures, the status union `"inProgress" | "completed" | "failed"`, and objective types including `guestsAndRating` and `monthlyRideIncome`. This is stronger evidence for the meaning of the field than an external scenario guide. The same file specifies guest `happiness` on a 0–255 scale and `park.getMonthlyExpenditure(type)`, which returns current and historical monthly finance categories.

**Status:** Authoritative API reference **researched**; exposed fields are **not yet all validated through the installed API-111-generated Python client against runtime API 124**.

## 3. Related implementations and applicability

| Source | Evidence from source | Relevant reuse | Adoption status | Compatibility / limitation | License status |
|---|---|---|---|---|---|
| [OpenRCT2/OpenRCT2](https://github.com/OpenRCT2/OpenRCT2), [v0.5.6 API definitions](https://raw.githubusercontent.com/OpenRCT2/OpenRCT2/v0.5.6/distribution/scripting/openrct2.d.ts) | Official game engine, scenario status/objectives, guests, finance API | Ground-truth outcome meanings; game mechanics | **In use** as engine; API **researched** | Exact 0.5.6 reference preferred to develop branch | GPL-3.0-or-later in repository; follow its terms if redistributing engine code |
| [MaukWM/openrct2-bridge](https://github.com/MaukWM/openrct2-bridge) | JSON-over-TCP plugin; `scenario` state queries, game actions, tick control | Bridge and read-only scenario queries | **In use** as installed dependency | Runtime API 124 while client generated for 111; endpoint-level testing needed | MIT |
| [MaukWM/pyrct2](https://github.com/MaukWM/pyrct2) and [generated state client](https://raw.githubusercontent.com/MaukWM/pyrct2/main/pyrct2/_generated/state.py) | `RCT2.launch`, `game.execute`, `game.state.scenario_status`, `scenario_objective`, guest models | Local park resets; control; authoritative scenario queries | **In use** as package; scenario getters **candidate** | Documented v0.5.0 target; typed ride validation error already observed | MIT |
| [MaukWM/pyrct2-agent](https://github.com/MaukWM/pyrct2-agent), [agent loop](https://raw.githubusercontent.com/MaukWM/pyrct2-agent/main/src/pyrct2_agent/agent.py) | Existing scenario-status termination check | Adapt success/failure-check pattern | **Reviewed; candidate** | LLM agent, not PPO/Q-learning; treats failed and completed together; its setup can use cheats | MIT |
| [BenDaSpur/openrct2-mcp](https://github.com/BenDaSpur/openrct2-mcp) | `get_park_overview` includes scenario objective; `park_health_report_tool` and guest tools; park operations | Reference for richer telemetry, health aggregation, later legal actions | **Reviewed; candidate** | Tested by author on Mac with OpenRCT2 0.5.1, not 0.5.6; separate MCP layer may be unnecessary | MIT; inspect `NOTICE` before redistribution |
| [Skyfall-Research/OpenRCT2-public](https://github.com/Skyfall-Research/OpenRCT2-public) | Custom Python game interface; park financial inspection, action logging/replay | Episode logging/evaluation architecture | **Reviewed; candidate** | Requires specific older development build and own bridge; don't replace working bridge | MIT |
| [markusklock/openrct2_gym](https://github.com/markusklock/openrct2_gym) | Gymnasium wrapper for coaster construction | Environment structure, action validation, reward timing | **Reviewed; reference only** | Coaster building rather than scenario-economics; live simulation waiting costs | **No repository license verified**; do not copy code pending permission/license check |
| [campbelljc/rctrl](https://github.com/campbelljc/rctrl) and [Campbell & Verbrugge (2025)](https://dblp.dagstuhl.de/rec/conf/fdg/CampbellV25.html) | RL for RollerCoaster Tycoon park decisions, uses OpenRCT2 fork | Related-work comparison for spatial/multi-decision RL and reward tradeoffs | **Reviewed; research citation** | Requires an engine fork; not a drop-in replacement | **No repository license verified**; cite research, do not copy code pending review |

## 4. Code provenance and reuse ledger (current project)

This ledger records **what is actually running**, not merely ideas from other repositories. The present project source files were built during the development workflow; no line-by-line source-code comparison with the author's local repository has been performed. Treat provenance details as verified only to the extent supported by the completed local notebook tests.

| Local component | Third-party dependency / source of behavior | Project-specific work | Evidence / status |
|---|---|---|---|
| Installed `pyrct2` + `openrct2-bridge` | MaukWM repositories | Installed and configured local bridge | **In use**; TCP connection, `get_version`, game clock, ride reads and price action tested |
| `src/bridge/observations.py` | Bridge raw `rides` endpoint | Narrow ride observations and cumulative deltas | **Locally adapted** around existing API; notebook tests successful |
| `src/bridge/actions.py` | Bridge `ridesetprice`, `get_version`, and `rides` | Version guard, legitimate ride-price action, verification | **Locally adapted**; price changed and restored successfully |
| `src/bridge/timing.py` | `pyrct2.advance_ticks` and bridge `date` | Measured +1 tick discrepancy and verified `N-1` adjustment for tested intervals | **Locally adapted**; requests of 2, 16, and 1024 matched actual advancement |
| `src/env/openrct2_env.py` | `pyrct2`, Gymnasium | Scenario-aware observation, action-step, reward, reset and episode truncation | **Locally developed wrapper**; three-step Crazy Castle test completed |
| `src/rewards/objectives.py` | OpenRCT2 game-objective semantics; no verified copied source | Provisional scenario progress shaping; cash and guest-growth components | **Locally developed**; numerical goal progress/reward used in notebook |
| Scenario reader (`scenario.name`, `scenario.status`, `scenario.objective`) | Existing `openrct2-bridge` endpoints used through `game.execute()` | Strict status classification, save-objective validation, direct integration in Gymnasium wrapper | **Verified locally on Crazy Castle**; environment integration code prepared, not yet run by user |
| Future guest-happiness reader | Official `Guest.happiness` and `pyrct2` guest state | In-park filtering, mean happiness, low-happiness fraction | **Planned**; validate raw data first |
| Future monthly-finance reader | Official `park.getMonthlyExpenditure` | Ride-income verification and unit/sign checks | **Planned**; bridge method exposure not yet confirmed |

### Key safeguards

- **Never mark `failed` as success.** Some existing agent code stops on any non-`inProgress` status; this is not a valid win classifier for the RL comparison.
- **Keep gameplay authentic.** Observation queries are read-only, and permitted actions must be normal game actions; avoid cheats and directly setting outcomes.
- **Document API compatibility.** Confirm individual endpoints with v0.5.6 + bridge 1.8.0 before relying on them. The generated client targets API v111 while runtime reports v124.
- **Don't infer causal impact from consecutive steps.** Compare policies over matched saves and evaluation horizons; a positive cash step with zero ride customers need not be due to pricing.
- **Separate source use from copying.** Installed MIT packages are dependencies. If any upstream implementation is later copied or substantially adapted into repository source, record the repository URL, file path, commit SHA, changes, and license obligations here.

## 5. Priority integration plan

**Read-only test completed on 2026-11-30 (no new plugin):**

```python
from pyrct2.client import RCT2

with RCT2.launch(str(BASELINE), headless=True, start_paused=True) as game:
    for endpoint in ("scenario.name", "scenario.status", "scenario.objective"):
        result = game.execute(endpoint)
        print(endpoint, result)
```

After confirmation: add a small scenario telemetry wrapper (rather than copy a whole LLM agent), record raw `scenario.status` in `info`, set `terminated=True` if and only if `status` becomes `completed` or `failed`, separately report success/failure, and leave the configured step/time limit as `truncated=True`. Test both terminal statuses where practical using game-permitted trajectories; do not fabricate completions by mutating game state. In long-horizon experiments, decide in advance whether beyond-objective evaluation occurs at victory or over a fixed post-victory interval, and keep that rule identical across policies.

Then validate `game.execute("guests")`/typed guests, followed by finance data. If the Python bridge does not expose the finance method, reuse existing read-only plugin patterns without modifying game accounting.

## 6. License and attribution practice

This project will maintain attribution in **this file and the project report** rather than placing a provenance comment on every code block. However, **documentation alone does not override license requirements**. If third-party source is redistributed, preserve required copyright/license notices and include applicable license text(s). MIT-licensed packages can ordinarily be used as installed dependencies; their notices belong with the redistributed software when required. For OpenRCT2's GPL-licensed engine, do not imply that the full engine is part of the student repository unless it actually is. Sources with no verified license should be treated as research references only until permission or a license is confirmed.

For each future copied/adapted source, add one entry here containing: upstream URL and file path, pinned commit hash, actual local files that incorporate it, scope of alteration, license, and validation result. Do not backfill a claim of copying merely because a local method follows a publicly documented API.

## 7. References

1. OpenRCT2 contributors. *OpenRCT2*, v0.5.6, scripting API (`openrct2.d.ts`). https://github.com/OpenRCT2/OpenRCT2/tree/v0.5.6 ; https://raw.githubusercontent.com/OpenRCT2/OpenRCT2/v0.5.6/distribution/scripting/openrct2.d.ts
2. MaukWM. *openrct2-bridge*. https://github.com/MaukWM/openrct2-bridge
3. MaukWM. *pyrct2*, generated client `pyrct2/_generated/state.py`. https://github.com/MaukWM/pyrct2 ; https://raw.githubusercontent.com/MaukWM/pyrct2/main/pyrct2/_generated/state.py
4. MaukWM. *pyrct2-agent*, `src/pyrct2_agent/agent.py`. https://github.com/MaukWM/pyrct2-agent ; https://raw.githubusercontent.com/MaukWM/pyrct2-agent/main/src/pyrct2_agent/agent.py
5. BenDaSpur. *openrct2-mcp*. https://github.com/BenDaSpur/openrct2-mcp
6. Skyfall Research. *OpenRCT2-public*. https://github.com/Skyfall-Research/OpenRCT2-public
7. markusklock. *openrct2_gym*. https://github.com/markusklock/openrct2_gym
8. Campbell, J., and Verbrugge, C. (2025). *Playing RollerCoaster Tycoon with Reinforcement Learning*. Foundations of Digital Games. https://dblp.dagstuhl.de/rec/conf/fdg/CampbellV25.html ; research code https://github.com/campbelljc/rctrl

**Document maintenance:** Update the ledger when a new external component is actually adopted. Cite the relevant primary paper(s) in the academic report; use the code provenance ledger for software implementation details. Before final submission, pin code revisions used for any directly repurposed source.


## 8. Verified scenario telemetry and native objective semantics (2026-11-30 update)

The user's installed OpenRCT2 0.5.6 / bridge 1.8.0 returned the following read-only values from the actual `RL_Economic_Baseline.park`:

```text
scenario.name       Crazy Castle
scenario.status     inProgress
scenario.objective  {type: guestsBy, guests: 1500, year: 4,
                     length: null, excitement: 0, parkValue: 0,
                     monthlyIncome: 0}
```

**Upstream implementation confirmed:** [OpenRCT2 v0.5.6 `ScenarioObjective.cpp`](https://github.com/OpenRCT2/OpenRCT2/blob/v0.5.6/src/openrct2/scenario/ScenarioObjective.cpp), particularly `Objective::CheckGuestsBy` and `Objective::Check`.

`CheckGuestsBy` requires park rating **at least 600** and guest count **at least `NumGuests`** at the specified deadline; it can also succeed earlier when the engine's *AllowEarlyCompletion* setting is active. The rating condition is enforced by engine code but **not explicitly returned as a rating field in the `scenario.objective` payload**. The game's `guestsBy` and `guestsAndRating` are **distinct native objective types** with different completion/failure behavior. The existing custom `ScenarioGoal(kind="guests_and_rating")` was a useful numerical proxy for the same threshold pair but should **not** be presented as the native objective type.

**Integration decision:** Reuse the already verified raw bridge scenario endpoints directly. On environment reset, check saved scenario identity and guest objective. On every `step()`, derive `terminated` from native status (`completed` or `failed`), derive `scenario_success` only from `completed`, and reserve `truncated` for experiment step limits. Do not infer victory from shaped reward or temporary threshold achievement. The revised `openrct2_env_scenario_status.py` is an **implementation candidate**, not a claimed passed Mac test; integrate only after local smoke testing.

**Additional upstream finding:** For monthly ride income, `Objective::CheckMonthlyRideIncome` reads `park.expenditureTable[1][ExpenditureType::parkRideTickets]`—the **last completed month** (index 1), not the incomplete current month. This should guide Dusty Greens telemetry validation and future reward design, without relying on an untested bridge finance endpoint.

**Provenance:** No upstream scenario checker source has been copied into the Python implementation; it calls existing public bridge endpoints and implements project-specific success/evaluation logic. Source: OpenRCT2 contributors, v0.5.6, `src/openrct2/scenario/ScenarioObjective.cpp` (GPL-3.0-or-later; used here as reference, not distributed engine source).


## 2026-11-30 repository rebuild — current integration register

The uploaded project archive included `pyrct2` 0.10.0's generated source in
its local `.venv`. That installed package was inspected to identify existing
`StaffProxy.hire`, `MarketingProxy.run_campaign`, `ResearchProxy.set_funding`,
`RidesProxy.place_flat_ride`, `RidesProxy.place_stall`,
`RidesProxy.create_tracked_ride`, `PathsProxy.place_line` and raw action
argument models. The rebuilt repository **does not vendor pyrct2 code**; it
uses `pyrct2==0.10.0` as an installed dependency and dispatches to its public
methods/native gameplay-action endpoints. Higher-level action dispatch
(`src/gameplay/controller.py`) and mask/catalog are project-specific code.

Project-specific observations were carried forward from the user's working
modules; `bridge/telemetry.py` integrates the verified raw `park.guests`,
`guests`, `scenario.status`, `scenario.objective`, `rides`, and `park` endpoints.
The discrepancy between 141 guest entities and 132 true in-park guests is
resolved by using `park.guests` for scenario progress and `isInPark` for
happiness survey inclusion. The action catalog includes unverified operations
and spatial construction **disabled by default**, with no claim that arbitrary
custom coaster construction is already implemented.

Future reuse candidates: [openrct2-mcp](https://github.com/BenDaSpur/openrct2-mcp)
for construction plans and park-management tools;
[openrct2_gym](https://github.com/markusklock/openrct2_gym) for tracked coaster
RL design; [Skyfall-Research/OpenRCT2-public](https://github.com/Skyfall-Research/OpenRCT2-public)
for scenario-level agent evaluation. None is copied into the rebuilt repository.
Check licenses and preserve notices before directly copying third-party code.

Stable-Baselines3's PPO will be installed as a dependency, not reimplemented.
The shallow Q-learning baseline is original project code. Neither agent can
reasonably be claimed to solve Crazy Castle until long-horizon training has
completed and official `scenario.status == "completed"` is observed.

## Construction-system reuse update (2026-11-30)

**Sources consulted:** [pyrct2 world/map queries](https://github.com/MaukWM/pyrct2/blob/main/pyrct2/world/_world.py) (tile size, bounding queries, surface ownership and collision elements), [pyrct2 building examples](https://github.com/MaukWM/pyrct2#building-a-park) (paths, stalls, flat rides), [openrct2-bridge](https://github.com/MaukWM/openrct2-bridge) (native gameplay and spatial query transport), [openrct2-mcp](https://github.com/BenDaSpur/openrct2-mcp) (survey/plan/build/verify workflow), and the [OpenRCT2 0.5.6 scripting API](https://github.com/OpenRCT2/OpenRCT2/blob/v0.5.6/distribution/scripting/openrct2.d.ts). The `pyrct2` and bridge repositories identify MIT licences; `openrct2-mcp` also identifies an MIT licence.

**Already reused:** `pyrct2`'s installed package carries out native path, stall, and flat-ride actions through the project's existing bridge. The revised `controller.py` surrounds these normal gameplay calls with temporary unpause/re-pause, not gameplay cheats. The original `gameplay.construction.py` module builds candidates using native read-only map data. The new validation script independently launches unsaved parks and records true postconditions.

**Adaptation / research distinction:** We have repurposed an existing high-level game API for scenario-aware RL action selection. Our contribution is a constrained geometry/ownership filter and observable verification layer for construction actions, not a new implementation of OpenRCT2 ride physics, collision resolution or guest routing.

**Not yet claimed:** Flat-ride station and queue route validation, affordability guarantees, live-tested guest accessibility, full coaster construction, and agent training. Candidate generation and offline tests must not be presented as completed OpenRCT2 experiments.


## Guest-access construction adaptation (2026-11-30)

**Existing interfaces reused, not copied:** The installed `pyrct2==0.10.0`
code in `pyrct2/park/_rides.py` documents a center-tile anchor for odd-square
flat rides, validates station entrances/exits on footprint-adjacent tiles, and
provides `RideEntity.is_entrance_reachable()` and
`RideEntity.is_exit_reachable()`. The installed
`pyrct2/park/_paths.py` provides `PathsProxy.place(..., queue=True)` and
`PathsProxy.is_connected()` using footpath edge bitmasks and heights. We call
these already available interfaces from the project-specific construction
planner and validation layer. Original project code implements a bounded
owned-flat-land route search and emits composite ride+queue+exit plans.

The first actual run confirmed construction of one path tile and one open
Burger Bar, but the Merry-Go-Round failed guest-path verification. That is
experimental evidence, not upstream verification. The access patch is
currently **offline-tested only**; local gameplay results must be recorded
before declaring live success. The OpenRCT2 native route and ride-status
mechanisms remain authoritative. No upstream source was vendored.

References: [pyrct2](https://github.com/MaukWM/pyrct2),
[openrct2-mcp](https://github.com/BenDaSpur/openrct2-mcp), and
[OpenRCT2's footpath guidance](https://docs.openrct2.io/en/latest/playing/footpath/).

## 2026-11-30 — Experimental training pipeline and premade ride scope update

- **Existing `pyrct2` code reused as a dependency (MIT upstream):** Generated
  `RideObjects` metadata, `ObjectsProxy.is_loaded`, `RidesProxy.place_flat_ride`,
  and walking-path methods. This update adds a dynamic RL action selector on top;
  no third-party source code was copied into these modules.
- **Existing `sb3-contrib` implementation reused as a dependency:**
  `MaskablePPO` and `ActionMasker`; tabular Q-learning is project-specific code.
- **Existing premade saved-track design reference:**
  https://github.com/BenDaSpur/openrct2-mcp
  documents `list_premade_track_designs_tool`,
  `load_premade_track_design_tool`, and `coaster_fit_design_tool` as a
  complete pretrained design-loading pipeline. This has **not** yet been
  connected to our local `pyrct2` bridge. No TD6 files or MCP source code were
  copied into this project.
- **Native prebuilt design catalog:**
  https://github.com/OpenRCT2/OpenRCT2/wiki/Track-designs
  documents prebuilt TD6 design names from RCT2 and expansions.
- **This project's additions:** `src/gameplay/dynamic.py` dynamically matches
  loaded stock 3x3 rides/shops to mapped placement candidates; the experimental
  catalog keeps stable RL action indices; `scripts/full_rl_run.py` trains and
  evaluates both algorithms with the same initial save; `scripts/inspect_premade_rides.py`
  lists what is actually loaded vs. not yet supported. All dynamic constructions
  remain unverified on the user's Mac until guest-connected construction works.
