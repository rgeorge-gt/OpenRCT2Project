"""Measure real OpenRCT2 restart and per-step costs without training an agent.

Run only when no GUI/headless OpenRCT2 is using the shared plugin storage:
    .venv/bin/python scripts/profile_runtime.py --episodes 2 --steps 4 --ticks 64

Every episode restores the same saved baseline in a fresh process. This tool
never modifies the baseline save or calls park-management actions (wait only).
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from env.openrct2_env import OpenRCT2Env

BASE = Path.home() / 'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'
CATALOG = ROOT / 'config/actions_training_verified.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=BASE)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--ticks', type=int, default=64)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reset_profile.json')
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1 or args.ticks < 2:
        parser.error('Require episodes>=1, steps>=1 and ticks>=2')
    env = OpenRCT2Env(args.baseline, args.catalog, max_steps=args.steps,
                      ticks_per_step=args.ticks, mode='economic_2_month',
                      strict_actions=True, profile_resets=True)
    runs = []
    try:
        for ep in range(args.episodes):
            started = perf_counter()
            obs, info = env.reset(seed=ep)
            timing = {'reset_s': info['reset_diagnostics']['total_s'],
                      'launch_s': info['reset_diagnostics']['launch_s'],
                      'close_previous_s': info['reset_diagnostics']['close_previous_s'],
                      'catalog_mask_s': info['reset_diagnostics']['catalog_mask_s'],
                      'initial_snapshot_s': info['reset_diagnostics']['snapshot_validate_s'],
                      'step_advance_s': 0.0, 'step_observe_s': 0.0, 'steps': 0}
            for _ in range(args.steps):
                obs, reward, terminated, truncated, details = env.step(0)  # wait
                timing['steps'] += 1
                timing['step_advance_s'] += details['runtime_timing']['advance_s']
                timing['step_observe_s'] += details['runtime_timing']['snapshot_s']
                if terminated or truncated:
                    break
            timing['elapsed_s'] = round(perf_counter() - started, 3)
            timing['episode'] = ep
            runs.append(timing)
            print('PROFILE', json.dumps(timing, sort_keys=True), flush=True)
    finally:
        env.close()
    data = {'configuration': {'episodes': args.episodes, 'steps': args.steps,
                              'ticks': args.ticks, 'baseline': str(args.baseline)},
            'runs': runs,
            'mean_reset_s': mean(r['reset_s'] for r in runs),
            'mean_game_launch_s': mean(r['launch_s'] for r in runs),
            'mean_advance_s': mean(r['step_advance_s'] for r in runs),
            'mean_observation_s': mean(r['step_observe_s'] for r in runs)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    print('Saved:', args.output, flush=True)


if __name__ == '__main__':
    main()
