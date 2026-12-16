"""End-to-end *experimental* RL comparison using the real OpenRCT2 game.

Usage (from project root, after pip install -e '.[rl]'):
    bash scripts/run_full_scenario_priority.sh
    RESUME_RUN=results/full_scenario_priority_<timestamp> bash scripts/run_full_scenario_priority.sh

No simulation data are faked. The score CSV is written only after the real
OpenRCT2 environment has executed. A stock 3x3 ride may be chosen only when
its object is loaded and the map-aware planner has a candidate placement.
Saved TD6 designs are NOT yet supported by the pyrct2 bridge. Actions that fail
are penalized, not reported as successful builds. This is an exploratory run,
not a claim of successful scenario completion.
"""
from __future__ import annotations
import argparse
import csv
import json
import hashlib
import fcntl
import os
import tempfile
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from agents.q_learning import TabularQAgent, QConfig
from agents.run_artifacts import atomic_json, atomic_csv, save_q, load_q, save_ppo
from env.openrct2_env import OpenRCT2Env
from gameplay.catalog import read_catalog
from agents.heuristics import economic_heuristic_policy, integrated_heuristic
from agents.strategic import strategic_policy, guided_action, curriculum_plan
from agents.offline_replay import load_transitions, warmstart
from gameplay.preflight import validate_integrated
from rewards.objectives import ScenarioSignWeights
from rewards.integrated import WEIGHTS, V2_WEIGHTS, V3_WEIGHTS

BASE=Path.home()/'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'
ECONOMIC=ROOT/'config/actions_training_verified.json'
SCENARIO=ROOT/'config/actions_training_verified.json'


def make_env(args):
    sign_weights = None
    if args.reward_scheme == 'scenario_weighted_sign':
        sign_weights = ScenarioSignWeights(**json.loads(args.reward_config.read_text()))
    return OpenRCT2Env(args.baseline, args.catalog,
                       max_steps=args.steps, ticks_per_step=args.ticks,
                       strict_actions=False, mode=args.mode, finance_store=args.finance_store,
                       profile_resets=getattr(args, 'profile_resets', False),
                       reward_scheme=args.reward_scheme, scenario_sign_weights=sign_weights,
                       reset_tick_tolerance=args.reset_tick_tolerance,
                       baseline_reference=args.baseline_reference)


def do_episode(env, policy_name, policy, seed, trace=None, eval_episode=None):
    obs, initial = env.reset(seed=seed)
    total, errors, actions = 0.0, 0, Counter()
    elapsed_advance = 0.0
    elapsed_snapshot = 0.0
    component_totals = Counter()
    development=Counter()
    info = {'scenario_status': initial['scenario_status'], 'scenario_success': False}
    for step in range(env.max_steps):
        mask = env.get_action_mask()
        action = int(policy(obs, mask, env))
        if not mask[action]:
            raise RuntimeError(f'{policy_name} selected masked action {action}')
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        timing = info.get('runtime_timing', {})
        elapsed_advance += timing.get('advance_s', 0.0)
        elapsed_snapshot += timing.get('snapshot_s', 0.0)
        actions[info['action_name']] += 1
        errors += bool(info['action_error'])
        result=info.get('action_result') or {}
        if not info['action_error']:
            if result.get('built'):development['rides_built' if info['action_kind']=='flat_ride_build' else 'shops_built']+=1
            if result.get('demolished'):development['rides_demolished' if info['action_kind']=='ride_demolish' else 'shops_demolished']+=1
        components = info.get('reward_details', {}).get('components', {})
        component_totals.update(components)
        if trace is not None:
            now = env.last_snapshot
            trace.append({
                'policy': policy_name, 'eval_episode': eval_episode, 'seed': seed,
                'decision': step + 1, 'action': info['action_name'],
                'action_error': info['action_error'] or '', 'reward': round(float(reward), 6),
                'cumulative_reward': round(total, 6), 'reward_components': json.dumps(components, sort_keys=True),
                'ticks': int(now['ticks']), 'guests': now['guests'], 'rating': now['rating'],
                'happiness': now['guest_happiness']['mean_happiness'],
                'cash_raw': now['cash'], 'bank_loan_raw': now['bank_loan'],
                'debt_adjusted_cash_raw': now['cash'] - now['bank_loan'],
                'interval_operating_profit_raw': info.get('operating_profit_delta_raw'),
                'operating_profit_rate_raw_per_1024_ticks': info.get('operating_profit_rate_raw_per_1024_ticks'),
                'native_scenario_status': now['scenario_status'],
                **({'legal_actions':int(np.count_nonzero(mask)),'policy_fallback':getattr(env,'_last_policy_fallback',False),'ppo_wait_probability':getattr(env,'_ppo_wait_probability',''),'ppo_entropy':getattr(env,'_ppo_entropy','')} if getattr(env,'v080_eval_diagnostics',False) else {}),
                **({'action_kind':info['action_kind'],'action_result':json.dumps(result,default=str),'finance_ledger_delta_raw':json.dumps(info.get('finance_ledger_delta_raw') or {}),'date':json.dumps(now.get('date',{})), 'legal_development_slots':sum(bool(m) and a.kind in ('flat_ride_build','stall_build','ride_demolish','shop_demolish') for m,a in zip(mask,env.specs))} if env.mode=='scenario_native' else {}),
            })
        if terminated or truncated:
            break
    s = env.last_snapshot
    start = initial['initial_state']
    finance = s.get('finance')
    starting_finance = start.get('finance')
    op_profit = (finance['operating_total_raw'] - starting_finance['operating_total_raw']
                 if finance is not None and starting_finance is not None else None)
    downtime = (sum((r.get('downtime') or 0) for r in finance['maintenance_rides'].values()) /
                max(1, len(finance['maintenance_rides'])) if finance is not None else None)
    return {
        'policy': policy_name, 'eval_episode': eval_episode, 'seed': seed, 'return': round(total, 6),
        'initial_ticks': start['ticks'],
        'startup_tick_offset': initial['reset_diagnostics']['startup_tick_offset'],
        'rating_initial': start['rating'], 'cash_initial_raw': start['cash'],
        'guest_target_met': s['guests'] >= 1500,
        'both_scenario_thresholds_met': s['guests'] >= 1500 and s['rating'] >= 600,
        'steps': step + 1, 'simulated_ticks': int(s['ticks']-initial['initial_state']['ticks']),
        'status': s['scenario_status'], 'scenario_success': bool(s['scenario_status']=='completed'),
        'guests_initial': initial['initial_state']['guests'], 'guests_final': s['guests'],
        'guest_growth': s['guests']-initial['initial_state']['guests'],
        'rating_final': s['rating'], 'cash_final_raw': s['cash'],
        'cash_change_raw': s['cash']-initial['initial_state']['cash'],
        'loan_change_raw': s['bank_loan']-initial['initial_state']['bank_loan'],
        'debt_adjusted_cash_change_raw': (s['cash']-s['bank_loan']) - (initial['initial_state']['cash']-initial['initial_state']['bank_loan']),
        'rating_change': s['rating']-initial['initial_state']['rating'],
        'happiness_final': round(s['guest_happiness']['mean_happiness'] or 0, 4),
        'unhappy_fraction_final': round(s['guest_happiness']['unhappy_fraction'] or 0, 5),
        'total_rides_final': len(s['rides']),
        **({'total_rides_initial':len(start['rides']),'native_date_final':json.dumps(s['date']), **{k:development[k] for k in ('rides_built','shops_built','rides_demolished','shops_demolished')}} if env.mode=='scenario_native' else {}),
        'objective_mode': env.mode, 'reward_scheme': env.reward_scheme,
        'reward_components': json.dumps(dict(component_totals),sort_keys=True),
        'two_month_horizon_reached': (env.mode == 'economic_2_month' and
                                     int(s['ticks']-initial['initial_state']['ticks']) >= 32768),
        'operating_profit_raw': round(op_profit, 3) if op_profit is not None else '',
        'staff_final': len(finance['staff']) if finance is not None else '',
        'ride_downtime_percent_final': round(downtime, 3) if downtime is not None else '',
        'happiness_constraint_met': (s['guest_happiness']['mean_happiness'] is not None
                                     and s['guest_happiness']['mean_happiness'] >= 170),
        'rating_constraint_met': s['rating'] >= 600,
        'action_errors': errors, 'actions': json.dumps(dict(actions), sort_keys=True),
        'reset_s': initial.get('reset_diagnostics', {}).get('total_s', 0.0),
        'advance_s': round(elapsed_advance, 3),
        'snapshot_s': round(elapsed_snapshot, 3),
    }


def log_training_step(output, phase, attempt, step, obs, action, reward, info, env, terminated=False, truncated=False, **extra):
    s=info['native_metrics']
    row=dict(phase=phase,attempt=attempt,step=int(step),action_index=int(action),observation=np.asarray(obs).tolist(),reward=float(reward),
             action=info['action_name'],action_kind=info['action_kind'],executed=info['action_executed'],error=info['action_error'],result=info['action_result'],
             reward_components=info['reward_details']['components'],cash_raw=s['cash'],loan_raw=s['bank_loan'],guests=s['guests'],rating=s['rating'],
             happiness=info['native_happiness'],date=s.get('date'),ticks=s['ticks'],operating_profit_raw=info.get('operating_profit_delta_raw'),
             finance_ledger_delta_raw=info.get('finance_ledger_delta_raw'),runtime=info['runtime_timing'],scenario_status=info['scenario_status'],terminated=bool(terminated),truncated=bool(truncated), **extra)
    with (output/'training_steps.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')


def decision_gamma(args):
    # Keep the discount per native tick constant across decision intervals.
    return .9975 ** (args.ticks/1024) if args.reward_scheme=='integrated_magnitude_v3' else .9975

def train_q(args, output):
    env=make_env(args)
    agent=TabularQAgent(env.action_space.n, env.observation_space.shape[0], seed=args.seed, config=QConfig(epsilon=.7,gamma=decision_gamma(args)) if args.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3') else None)
    records=[]
    adaptive=getattr(args,'strategic_v080',False)
    replay=[]
    if adaptive:
        env.heuristic_probe_passed=bool(getattr(args,"heuristic_probe_passed",False))
        agent.config.supported_only=True
        agent.edges[6]=(1.01,1.5,2.5);agent.edges[7]=();agent.edges[19]=()
        for run in args.replay_dir:
            transitions, audit=load_transitions(run,args.catalog,args.baseline,args.ticks)
            replay.extend(transitions);print('Offline replay:',run,audit,flush=True)
            atomic_json(output/('replay_'+Path(run).name+'.json'),audit)
        updates=warmstart(agent,replay,passes=args.replay_passes,seed=args.seed)
        atomic_json(output/'offline_replay.json',{'transitions':len(replay),'updates':updates,'source_runs':[str(p) for p in args.replay_dir], 'method':'behavior-supported Q updates; no evaluation data'})
        save_q(output/'q_offline_policy.npz',agent,[])
        print('Offline Q warmstart updates:',updates,flush=True)
    schedule=(curriculum_plan() if adaptive else []) + [('full',None)]*args.q_episodes
    live_replay=[]
    try:
        checkpoint = output/'q_policy.npz'
        if args.resume and checkpoint.exists():
            records = load_q(checkpoint, agent)
            atomic_json(output/'q_training.json', records)
            print(f'Resuming Q from {len(records)} completed episodes', flush=True)
        for episode in range(len(records), len(schedule)):
            stage, horizon=schedule[episode]
            env.curriculum_ticks=horizon
            obs, initial=env.reset(seed=args.seed+episode)
            action_sources=Counter()
            print("Q training stage:",stage,"horizon:",horizon,flush=True)
            total=0.0
            attempt=f"q-{episode}-{datetime.now(timezone.utc).isoformat()}"
            errors=0
            dev=Counter()
            for t in range(args.steps):
                mask=env.get_action_mask()
                if adaptive:
                    progress=(episode+(t/max(1,args.steps)))/max(1,len(schedule))
                    action,source=guided_action(agent,obs,mask,env,min(1.,progress),stage)
                else:
                    action=agent.act(obs, mask=mask, training=True);source='epsilon_greedy'
                action_sources[source]+=1
                nxt, reward, terminated, truncated, info=env.step(action)
                if args.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3'):log_training_step(output,'q',attempt,t+1,nxt,action,reward,info,env,terminated,truncated, **({'before_observation':obs.tolist(),'before_mask':mask.tolist(),'next_mask':info['action_mask'],'ticks_advanced':info['ticks_advanced'],'stage':stage,'action_source':source} if adaptive else {}))
                done=terminated or truncated
                next_mask=None if terminated else env.get_action_mask()
                # Curriculum truncation is not native failure. Bootstrap from real next state.
                agent.update(obs, action, reward, nxt, terminated if adaptive else done, next_mask=next_mask,
                             gamma=.9975**(info['ticks_advanced']/1024) if adaptive else None)
                if adaptive and not info['action_error']:
                    live_replay.append((obs.copy(),action,float(reward),nxt.copy(),terminated,np.asarray(info['action_mask'],dtype=bool),info['ticks_advanced']))
                total += float(reward)
                errors += bool(info['action_error'])
                if not info['action_error'] and (info.get("action_result") or {}).get("built"):dev[info["action_kind"]]+=1
                if not info['action_error'] and (info.get("action_result") or {}).get("demolished"):dev[info["action_kind"]]+=1
                obs=nxt
                if (t+1) % args.progress_every == 0:
                    print(f'Q episode {episode+1}/{len(schedule)} ({stage}): {t+1}/{args.steps} decisions; reward={total:.3f}', flush=True)
                if done:
                    break
            # Decrease exploration without making learning fully greedy.
            agent.config.epsilon=max(0.05, agent.config.epsilon * 0.97)
            row={'episode':episode, 'attempt':attempt, 'return':round(total,5),'steps':t+1,
                 'scenario_status':info['scenario_status'], 'success':info['scenario_success'],
                 'guests':env.last_snapshot['guests'],'errors':errors,'epsilon':round(agent.config.epsilon,3)}
            row.update({'initial_ticks': initial['initial_state']['ticks'],
                        'startup_tick_offset': initial['reset_diagnostics']['startup_tick_offset'],
                        'rating_final': env.last_snapshot['rating'],
                        'cash_final_raw': env.last_snapshot['cash'],
                        'loan_final_raw': env.last_snapshot['bank_loan'],
                        'simulated_ticks': env.last_snapshot['ticks'] - initial['initial_state']['ticks']})
            if args.mode=="scenario_native":row["development_actions"]=dict(dev)
            if adaptive:row.update(stage=stage,curriculum_truncated=bool(info.get('curriculum_truncated')),action_sources=dict(action_sources))
            records.append(row)
            atomic_json(output/'baseline_reference.json', args.baseline_reference)
            save_q(checkpoint, agent, records)
            atomic_json(output/'q_training.json', records)
            print('Q',row,flush=True)
    finally:
        env.close()
    if adaptive and args.masked_dqn:
        from agents.masked_dqn import MaskedDQN
        dqn=MaskedDQN(agent.n_actions,args.seed)
        loss=dqn.train(replay+live_replay,steps=args.dqn_updates)
        dqn.save(output/'dqn_policy.pt')
        atomic_json(output/'dqn_training.json',{'historical_transitions':len(replay),'live_q_transitions':len(live_replay),'gradient_updates':args.dqn_updates,'loss_every_100':loss,'method':'masked Double DQN; behavior-supported historical backups; no additional live episodes'})
        agent.dqn=dqn
    return agent


def train_ppo(args, output):
    if args.ppo_timesteps <= 0:
        print('Skipping PPO (--ppo-timesteps 0)',flush=True)
        return None
    try:
        from agents.ppo import create_ppo
    except ImportError as exc:
        raise RuntimeError('Install PPO dependencies with pip install -e ".[rl]"') from exc
    env=make_env(args)
    if getattr(args,"strategic_v080",False):
        env.curriculum_schedule=[h for _,h in curriculum_plan()]
    try:
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.callbacks import BaseCallback
        target = output/'ppo_policy.zip'
        if args.resume and target.exists():
            # Only load a checkpoint created by this trusted local run.
            model = MaskablePPO.load(str(target), device='cpu')
            if model.num_timesteps < args.ppo_timesteps:
                from sb3_contrib.common.wrappers import ActionMasker
                model.set_env(ActionMasker(env, lambda inner: inner.get_action_mask()))
                print('Resuming PPO weights/optimizer at', model.num_timesteps,
                      'with a fresh park; interrupted trajectory is not replayed.', flush=True)
        else:
            model = create_ppo(env, seed=args.seed, n_steps=args.ppo_rollout,
                               batch_size=args.ppo_batch, device='cpu', **({'gamma':decision_gamma(args)} if args.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3') else {}), **({'ent_coef':.02} if getattr(args,'strategic_v080',False) else {}))
            if getattr(args,'strategic_v080',False):
                from agents.ppo_warmstart import warmstart_ppo
                audit=warmstart_ppo(model,output/'training_steps.jsonl') if getattr(args,"heuristic_probe_passed",False) else {"used":0,"reason":"candidate heuristic did not pass live stabilization probe"}
                atomic_json(output/'ppo_warmstart.json',audit)
        records = list(getattr(model, 'experiment_episodes', []))
        atomic_json(output/'ppo_training.json', records)

        class PPOProgress(BaseCallback):
            def __init__(self, interval):
                super().__init__()
                self.interval = max(1, interval)
                self.start = perf_counter()
                self.reward_total = 0.0
                self.errors = 0
                self.steps = 0
                self.dev=Counter()
                self.attempt=f"ppo-{datetime.now(timezone.utc).isoformat()}"

            def _on_step(self):
                self.reward_total += float(self.locals['rewards'][0])
                info = self.locals['infos'][0]
                self.errors += bool(info.get('action_error'))
                self.steps += 1
                if args.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3'):
                    terminal=bool(self.locals['dones'][0])
                    observation=info.get('terminal_observation') if terminal else self.locals['new_obs'][0]
                    log_training_step(output,'ppo',self.attempt,self.num_timesteps,observation,self.locals['actions'][0],self.locals['rewards'][0],info,env,terminal and not info.get('TimeLimit.truncated',False),terminal and info.get('TimeLimit.truncated',False), **({'before_observation':np.asarray(self.model._last_obs[0]).tolist(),'before_mask':np.asarray(self.locals['action_masks'][0]).tolist() if self.locals.get('action_masks') is not None else None,'next_mask':info['action_mask'],'ticks_advanced':info['ticks_advanced'],'curriculum_truncated':bool(info.get('curriculum_truncated'))} if getattr(args,'strategic_v080',False) else {}))
                result=info.get("action_result") or {}
                if not info.get("action_error") and (result.get("built") or result.get("demolished")):self.dev[info["action_kind"]]+=1
                if self.locals['dones'][0]:
                    records.append({'timesteps': self.num_timesteps, 'return': self.reward_total,
                                    'steps': self.steps, 'errors': self.errors,
                                    'attempt':self.attempt,'terminal_metrics':info.get('native_metrics'),
                                    'scenario_status': info.get('scenario_status'),
                                    'success': info.get('scenario_success'), **({'curriculum_truncated':bool(info.get('curriculum_truncated'))} if getattr(args,'strategic_v080',False) else {})})
                    if args.mode=='scenario_native':records[-1]['development_actions']=dict(self.dev)
                    self.dev.clear()
                    print('PPO episode', records[-1], flush=True)
                    self.reward_total, self.errors, self.steps = 0.0, 0, 0
                if self.num_timesteps % self.interval == 0:
                    print('PPO progress:', self.num_timesteps, '/', args.ppo_timesteps,
                          'timesteps; wall seconds:', round(perf_counter() - self.start, 1),
                          flush=True)
                return True

        callback = PPOProgress(args.progress_every)
        while model.num_timesteps < args.ppo_timesteps:
            # SB3 trains after collecting a full rollout. Save AFTER that update,
            # not inside _on_step where the current rollout is still untrained.
            model.learn(total_timesteps=args.ppo_rollout, reset_num_timesteps=False,
                        callback=callback)
            model.experiment_episodes = records
            save_ppo(target, model)
            atomic_json(output/'ppo_training.json', records)
            atomic_json(output/'ppo_checkpoint_progress.json',{'committed_timesteps':model.num_timesteps,'attempt':callback.attempt})
            print('PPO checkpoint:', model.num_timesteps, flush=True)
        return model
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=BASE)
    p.add_argument('--catalog',type=Path,default=None)
    p.add_argument('--mode',choices=('economic_2_month','scenario_4y','scenario_native'),
                   default='economic_2_month')
    p.add_argument('--finance-store',type=Path,default=None,
                   help='OpenRCT2 plugin.store.json (default Mac user-data directory)')
    p.add_argument('--reward-scheme',choices=('scenario_weighted_sign','economic_magnitude','legacy_scenario','integrated_magnitude','integrated_magnitude_v2','integrated_magnitude_v3'),
                   default='scenario_weighted_sign',help='Scenario-first by default; older rewards remain available')
    p.add_argument('--reward-config',type=Path,default=ROOT/'config/scenario_reward_weights.json')
    p.add_argument('--q-episodes',type=int,default=None)
    p.add_argument('--ppo-timesteps',type=int,default=None)
    p.add_argument('--ppo-rollout',type=int,default=64)
    p.add_argument('--ppo-batch',type=int,default=64)
    p.add_argument('--eval-episodes',type=int,default=None)
    p.add_argument('--steps',type=int,default=None)
    p.add_argument('--ticks',type=int,default=None)
    p.add_argument('--allow-short-smoke',action='store_true',
                   help='Permit shortened economic diagnostic (not a complete two-month benchmark)')
    p.add_argument('--fast-smoke',action='store_true',
                   help='Fast diagnostic preset: 64 actions x 64 ticks, one PPO episode, few restarts')
    p.add_argument('--profile-resets',action='store_true',
                   help='Print game launch, reset and observation timings; no change to simulation')
    p.add_argument('--progress-every',type=int,default=8,
                   help='Emit PPO progress every N decisions (default 8)')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--resume', action='store_true', help='Resume a matching run in --output')
    p.add_argument('--allow-unverified-actions', action='store_true',
                   help='Explicit opt-in to experimental, not live-verified action templates')
    p.add_argument('--reset-tick-tolerance', type=int, default=32,
                   help='Max initial clock offset; all other baseline counters remain exact')
    p.add_argument("--min-native-tps",type=float,default=120)
    p.add_argument("--max-native-hours",type=float,default=8)
    p.add_argument('--strategic-v080',action='store_true')
    p.add_argument('--replay-dir',type=Path,action='append',default=[])
    p.add_argument('--replay-passes',type=int,default=4)
    p.add_argument('--masked-dqn',action='store_true')
    p.add_argument('--dqn-updates',type=int,default=1000)
    args=p.parse_args()
    if args.strategic_v080:
        if args.resume: p.error('v0.8.0 starts fresh; interrupted artifacts are retained, not resumed')
        if args.mode!='scenario_native' or args.reward_scheme!='integrated_magnitude_v3' or args.ticks!=1024:
            p.error('v0.8.0 requires native v3 with 1024 ticks per decision')
        if not args.replay_dir or args.replay_passes<1 or args.dqn_updates<1:p.error('Supply compatible historical training directory and positive update counts')
    elif args.masked_dqn or args.replay_dir:p.error('Replay and DQN require --strategic-v080')
    if args.mode == "scenario_native":
        if args.reward_scheme not in ("integrated_magnitude","integrated_magnitude_v2","integrated_magnitude_v3"): p.error("Use an integrated reward")
        if args.allow_short_smoke or args.fast_smoke: p.error("Native scenario cannot use smoke horizon")
        args.catalog=args.catalog or ROOT/"config/actions_integrated_native.json"
        args.steps=args.steps or 132
        args.ticks=args.ticks or 4096
        args.q_episodes=args.q_episodes or 3
        args.ppo_timesteps=384 if args.ppo_timesteps is None else args.ppo_timesteps
        args.eval_episodes=args.eval_episodes or 1
        if args.steps*args.ticks < 524288: p.error("Native guard must cover Year 4")
        if args.min_native_tps <= 0 or args.max_native_hours <= 0: p.error("Native speed and runtime limits must be positive")
        if args.ppo_timesteps <= 0: p.error("Integrated experiment requires PPO")
    if args.catalog is None:
        args.catalog = ECONOMIC if args.mode == 'economic_2_month' else SCENARIO
    if args.reward_scheme == 'economic_magnitude' and args.mode != 'economic_2_month':
        p.error('economic_magnitude requires --mode economic_2_month')
    if args.reward_scheme == 'scenario_weighted_sign':
        if not args.reward_config.is_file():
            p.error(f'Reward configuration not found: {args.reward_config}')
        # Fail early on invalid weight names, instead of after starting the game.
        try:
            ScenarioSignWeights(**json.loads(args.reward_config.read_text()))
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            p.error(f'Invalid scenario reward configuration: {exc}')
    if args.fast_smoke:
        if args.mode != 'economic_2_month':
            p.error('--fast-smoke is only defined for the economic_2_month mode')
        if args.steps is not None or args.ticks is not None:
            p.error('--fast-smoke sets steps and ticks; do not pass --steps or --ticks')
        # One 4,096-tick episode rather than 16 x 4-decision episodes.
        # This is a diagnostic, *not* the two-month research experiment.
        args.steps, args.ticks = 64, 64
        args.allow_short_smoke = True
    if args.steps is None:
        args.steps = 64 if args.mode == 'economic_2_month' else 512
    if args.ticks is None:
        args.ticks = 512 if args.mode == 'economic_2_month' else 1024
    if args.q_episodes is None:
        args.q_episodes = 1 if args.fast_smoke else 8
    if args.ppo_timesteps is None:
        args.ppo_timesteps = 64 if args.fast_smoke else args.steps * args.q_episodes
    if args.eval_episodes is None:
        args.eval_episodes = 1 if args.fast_smoke else 2
    if args.progress_every < 1:
        p.error('--progress-every must be positive')
    if args.q_episodes < 1 or args.eval_episodes < 1 or args.steps < 1:
        p.error('Training/evaluation episodes and steps must be positive')
    if args.resume and args.output is None:
        p.error('--resume requires --output')
    if args.reset_tick_tolerance < 0:
        p.error('--reset-tick-tolerance must be nonnegative')
    if args.ppo_timesteps < 0 or args.ppo_rollout < 2 or args.ppo_batch < 2:
        p.error('Invalid PPO timestep/rollout/batch settings')
    if args.ppo_timesteps and (args.ppo_timesteps % args.ppo_rollout or
                               args.ppo_rollout % args.ppo_batch):
        p.error('PPO timesteps must be a multiple of rollout, and rollout a multiple of batch')
    if args.ticks < 2:
        p.error('Ticks per decision must be >= 2')
    if (args.mode == 'economic_2_month' and args.ticks * args.steps != 32768
            and not args.allow_short_smoke):
        p.error('Economic benchmark requires exactly 32768 ticks (two RCT months). '
                'Pass --allow-short-smoke for a shorter integration diagnostic.')
    if args.mode == 'scenario_4y' and args.steps * args.ticks != 524288:
        p.error('Four-year duration benchmark requires exactly 524288 ticks')
    if not args.baseline.is_file():
        p.error(f'Baseline not found: {args.baseline}')
    if not args.catalog.is_file():
        p.error(f'Catalog not found: {args.catalog}')
    if args.ppo_timesteps:
        try:
            import stable_baselines3, sb3_contrib
        except ImportError as exc:
            p.error(f'PPO dependencies unavailable: {exc}. Install -e \".[dev,rl]\" before training.')
    if args.strategic_v080:
        from agents.offline_replay import sha
        for run in args.replay_dir:
            source=json.loads((run/'configuration.json').read_text())
            if source['baseline_sha256']!=sha(args.baseline) or source['catalog_sha256']!=sha(args.catalog) or source['ticks']!=args.ticks:
                p.error(f'Incompatible replay source: {run}')
    action_specs=read_catalog(args.catalog)
    unverified = [a.name for a in action_specs if a.enabled and not a.tested]
    if unverified and not args.allow_unverified_actions and args.mode != "scenario_native":
        p.error(f'Unverified enabled actions: {unverified}. Use the verified catalog or explicitly opt in.')
    print('Requested action catalog:',len(action_specs),'actions,',
          sum(a.enabled for a in action_specs),'enabled templates.',flush=True)
    print('Mode:',args.mode,'reward:',args.reward_scheme,
          'decision horizon:',args.steps,'at',args.ticks,'ticks each',flush=True)
    print('Reset strategy: restart_from_baseline (verified, reproducible); '
          'each episode keeps one OpenRCT2 process alive for all its actions.',flush=True)
    if args.fast_smoke:
        print('FAST SMOKE: ~1 PPO episode for 64 requested timesteps; '
              '64 decisions x 64 ticks = 4096 game ticks.',flush=True)
    if args.allow_short_smoke and args.mode == 'economic_2_month':
        print('SMOKE TEST ONLY; not a complete two-month economic benchmark.', flush=True)
    if unverified:
        print('WARNING: unverified actions enabled:', unverified, flush=True)
    print('Failed game actions are recorded and penalized.', flush=True)
    output=args.output or ROOT/'results'/('full_run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    output.mkdir(parents=True,exist_ok=True)
    # One live engine runner per Mac user: exporter is shared between processes.
    lock = (Path.home()/'.openrct2_rl_experiment.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error('Another full RL experiment is running under this user')
    configuration = {
        **{k:str(v.resolve()) if isinstance(v,Path) else [str(x.resolve()) for x in v] if k=='replay_dir' else v for k,v in vars(args).items()
           if k not in ('resume','output') and (args.mode=='scenario_native' or k not in ('min_native_tps','max_native_hours'))},
        'run_schema': 8 if args.strategic_v080 else 7 if args.reward_scheme=='integrated_magnitude_v3' else 6 if args.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3') else 5 if args.mode=='scenario_native' else 3,
        **({'fast_binary':os.environ.get('OPENRCT2_RL_FAST_BINARY','stock'), 'integrated_reward_weights':(V3_WEIGHTS if args.reward_scheme=='integrated_magnitude_v3' else V2_WEIGHTS if args.reward_scheme=='integrated_magnitude_v2' else WEIGHTS)} if args.mode=='scenario_native' else {}),
        **({'source_sha256':hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT/'src').rglob('*.py')))+Path(__file__).read_bytes()).hexdigest()} if args.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3') else {}),
        **({'discount_gamma':decision_gamma(args)} if args.reward_scheme=='integrated_magnitude_v3' else {}),
        'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        'catalog_sha256': hashlib.sha256(args.catalog.read_bytes()).hexdigest(),
        'scenario_reward_weights': (json.loads(args.reward_config.read_text())
                                    if args.reward_scheme == 'scenario_weighted_sign' else None),
        'actions': [dict(name=a.name, kind=a.kind, args=a.args,enabled=a.enabled,tested=a.tested) for a in action_specs],
    }
    config_path = output/'configuration.json'
    if args.resume:
        if not config_path.exists() or json.loads(config_path.read_text()) != configuration:
            p.error('Resume refused: configuration or baseline/catalog/reward changed; use original settings')
    else:
        if config_path.exists():
            p.error('Output already contains a run; choose a new folder or use --resume')
        atomic_json(config_path, configuration)
    ref_path = output/'baseline_reference.json'
    args.baseline_reference = json.loads(ref_path.read_text()) if args.resume and ref_path.exists() else {}
    if args.mode=='scenario_native':
        revisions=output/'code_revision_history.json'
        history=json.loads(revisions.read_text()) if revisions.exists() else []
        if args.resume and not history:
            history.append({'version':'0.5.2 or earlier','note':'Existing checkpoint predates explicit revision tracking'})
        history.append({'version':'0.7.0' if args.reward_scheme=='integrated_magnitude_v3' else '0.6.0','resumed':bool(args.resume),
                        'utc':datetime.now(timezone.utc).isoformat(),
                        'note':'Debt-focused reward ablation; external storage and configuration fingerprint enforced' if args.reward_scheme=='integrated_magnitude_v3' else 'v0.6.0 integrated development and external experiment storage; configuration fingerprint enforced'})
        atomic_json(revisions,history)
    status_path = output/'run_status.json'
    atomic_json(status_path, {'status': 'running', 'phase': 'q_learning'})
    try:
        if args.mode=="scenario_native":
            with tempfile.TemporaryDirectory(prefix="openrct2-fast-") as td:
                os.environ["OPENRCT2_RL_FAST_MARKER"]=str(Path(td)/"advance")
                try:run_experiment(args,output,status_path)
                finally:os.environ.pop("OPENRCT2_RL_FAST_MARKER",None)
        else:run_experiment(args, output, status_path)
    except BaseException as exc:
        atomic_json(status_path, {**json.loads(status_path.read_text()), 'status': 'interrupted',
                                  'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        lock.close()


def run_experiment(args, output, status_path):
    if args.mode=="scenario_native":
        atomic_json(status_path,{"status":"running","phase":"integrated_preflight"})
        report={"passed":False}; preflight=make_env(args)
        try:
            validate_integrated(preflight,args,report)
            if args.strategic_v080 and os.environ.get('OPENRCT2_RL_FAST_BINARY'):
                from bridge.fidelity import verify_fast_fidelity
                report['passed']=False
                verify_fast_fidelity(preflight,args,report)
                report['passed']=True
        except BaseException as exc:
            report["error"]=str(exc);raise
        finally:
            preflight.close();atomic_json(output/"integrated_preflight.json",report)
        atomic_json(output/"baseline_reference.json",args.baseline_reference)
        atomic_json(status_path,{"status":"running","phase":"q_learning"})
    if getattr(args,'strategic_v080',False):
        probe=make_env(args)
        try:
            obs,initial=probe.reset(seed=args.seed+500)
            start=initial['initial_state']; total=0.; errors=0
            for _ in range(32):
                action=strategic_policy(probe,probe.get_action_mask(),develop=False,stage='stabilize')
                obs,r,done,trunc,info=probe.step(action);total+=r;errors+=bool(info['action_error'])
                if done or trunc:break
            s=probe.last_snapshot
            args.heuristic_probe_passed=(s['rating']>=600 and s['guests']>=start['guests'] and s['bank_loan']<=start['bank_loan']+20000 and s['cash']>=0 and errors<=2)
            audit={'passed':args.heuristic_probe_passed,'steps':probe.steps,'return':total,'errors':errors,
                   'initial_guests':start['guests'],'final_guests':s['guests'],'final_rating':s['rating'],
                   'final_cash_raw':s['cash'],'final_loan_raw':s['bank_loan'], 'native_status':s['scenario_status'],
                   'role':'short stabilization probe; not a four-year evaluation or expert certification'}
            atomic_json(output/'strategic_heuristic_probe.json',audit);print('Strategic heuristic probe:',audit,flush=True)
        finally:probe.close()
    q=train_q(args,output)
    atomic_json(status_path, {'status': 'running', 'phase': 'ppo'})
    ppo=train_ppo(args,output)
    atomic_json(status_path, {'status': 'running', 'phase': 'evaluation'})
    # Random actions are seeded per evaluation episode for reproducible runs.
    # env.reset(seed=...) does not alter the RNG state in an already saved park.
    rng=np.random.default_rng(args.seed)
    policies = {
        'wait': lambda obs, mask, env: 0,
        'random_legal': lambda obs, mask, env: int(rng.choice(np.flatnonzero(mask))),
        'profit_heuristic': lambda obs, mask, env: economic_heuristic_policy(env, mask),
        'q_learning': lambda obs, mask, env: q.act(obs, mask=mask, training=False),
    }
    if args.mode=='scenario_native':
        policies['profit_heuristic']=lambda obs,mask,env: integrated_heuristic(env,mask,develop=False)
        policies['development_heuristic']=lambda obs,mask,env: integrated_heuristic(env,mask,develop=True)
    if ppo is not None:
        policies['masked_ppo']=lambda obs, mask, env: int(ppo.predict(obs,action_masks=mask,deterministic=True)[0])
    if args.reward_scheme=='integrated_magnitude_v3':
        policies={name:policies[name] for name in ('wait','q_learning','masked_ppo','random_legal','profit_heuristic','development_heuristic')}
    if getattr(args,"strategic_v080",False):
        # Preserve the six original definitions; add improved baseline and optional DQN.
        policies['strategic_heuristic']=lambda obs,mask,env: strategic_policy(env,mask)
        if args.masked_dqn: policies['masked_dqn']=lambda obs,mask,env:q.dqn.act(obs,mask)
        policies={name:policies[name] for name in ('wait','q_learning','masked_ppo','strategic_heuristic','masked_dqn','random_legal','profit_heuristic','development_heuristic') if name in policies}
    env=make_env(args)
    env.v080_eval_diagnostics=getattr(args,'strategic_v080',False)
    if env.v080_eval_diagnostics:
        def q_evaluation(obs,mask,env):
            visits=q.visits.get(q.key(obs),np.zeros(q.n_actions,dtype=int))
            env._last_policy_fallback=not bool(np.any(np.asarray(mask)&(visits>0)))
            return q.act(obs,mask=mask,training=False)
        policies['q_learning']=q_evaluation
        def ppo_evaluation(obs,mask,env):
            import torch
            with torch.no_grad():
                x,_=ppo.policy.obs_to_tensor(obs)
                d=ppo.policy.get_distribution(x,action_masks=np.asarray(mask,dtype=bool)[None,:])
                prob=d.distribution.probs.detach().cpu().numpy()[0]
                env._ppo_wait_probability=float(prob[0]);env._ppo_entropy=float(d.entropy().detach().cpu().numpy()[0])
                return int(np.argmax(np.where(mask,prob,-np.inf)))
        policies['masked_ppo']=ppo_evaluation
    journal = output/'evaluation_checkpoint.json' 
    saved = json.loads(journal.read_text()) if args.resume and journal.exists() else {'rows': [], 'steps': []}
    evaluations, evaluation_steps = saved['rows'], saved['steps']
    completed = {(r['policy'], r['eval_episode']) for r in evaluations}
    atomic_csv(output/'evaluation.csv', evaluations)
    atomic_csv(output/'evaluation_steps.csv', evaluation_steps)
    try:
        for name, policy in policies.items():
            for ep in range(args.eval_episodes):
                if (name, ep) in completed:
                    continue
                # Independently seed each evaluation episode, including resumed ones.
                rng = np.random.default_rng(args.seed+1000+ep)
                if getattr(args,'strategic_v080',False) and name=='q_learning': q.rng=np.random.default_rng(args.seed+1000+ep)
                trace = []
                env._last_policy_fallback=False
                env._ppo_wait_probability="";env._ppo_entropy=""
                row=do_episode(env,name,policy,args.seed+1000+ep,
                               trace=trace, eval_episode=ep)
                evaluations.append(row)
                evaluation_steps.extend(trace)
                atomic_json(journal, {'rows': evaluations, 'steps': evaluation_steps})
                atomic_csv(output/'evaluation.csv', evaluations)
                atomic_csv(output/'evaluation_steps.csv', evaluation_steps)
                print('EVAL',row,flush=True)
    finally:
        env.close()
    summary={}
    for name in policies:
        group=[r for r in evaluations if r['policy']==name]
        summary[name]={
            'episodes':len(group),
            'mean_return':round(float(np.mean([r['return'] for r in group])),5),
            'scenario_success_rate':float(np.mean([r['scenario_success'] for r in group])),
            'guest_target_rate':float(np.mean([r['guest_target_met'] for r in group])),
            'both_thresholds_rate':float(np.mean([r['both_scenario_thresholds_met'] for r in group])),
            'mean_final_guests':round(float(np.mean([r['guests_final'] for r in group])),3),
            'mean_final_rating':round(float(np.mean([r['rating_final'] for r in group])),3),
            'mean_simulated_ticks':float(np.mean([r['simulated_ticks'] for r in group])),
            'mean_guest_growth':round(float(np.mean([r['guest_growth'] for r in group])),3),
            'mean_final_happiness':round(float(np.mean([r['happiness_final'] for r in group])),3),
            'mean_cash_change_raw':round(float(np.mean([r['cash_change_raw'] for r in group])),3),
            'mean_loan_change_raw':round(float(np.mean([r['loan_change_raw'] for r in group])),3),
            'mean_debt_adjusted_cash_change_raw':round(float(np.mean([r['debt_adjusted_cash_change_raw'] for r in group])),3),
            'mean_rating_change':round(float(np.mean([r['rating_change'] for r in group])),3),
            'mean_action_errors':round(float(np.mean([r['action_errors'] for r in group])),3),
            'mean_reset_wall_s':round(float(np.mean([r['reset_s'] for r in group])),3),
            'mean_advance_wall_s':round(float(np.mean([r['advance_s'] for r in group])),3),
            'mean_snapshot_wall_s':round(float(np.mean([r['snapshot_s'] for r in group])),3),
            'happiness_constraint_rate': float(np.mean([r['happiness_constraint_met'] for r in group])),
            'rating_constraint_rate': float(np.mean([r['rating_constraint_met'] for r in group])),
            'mean_operating_profit_raw': (round(float(np.mean([r['operating_profit_raw'] for r in group])), 3)
                                          if group[0]['operating_profit_raw'] != '' else None),
            'std_operating_profit_raw': (round(float(np.std([r['operating_profit_raw'] for r in group])), 3)
                                         if group[0]['operating_profit_raw'] != '' else None),
            'reward_component_means': {k:round(float(np.mean([json.loads(r['reward_components']).get(k,0) for r in group])),5)
                                      for k in sorted(set().union(*(json.loads(r['reward_components']) for r in group)))},
        }
        if args.mode=='scenario_native':
            for k in ('rides_built','shops_built','rides_demolished','shops_demolished'):
                summary[name]['mean_'+k]=float(np.mean([r[k] for r in group]))
    atomic_json(output/'summary.json', summary)
    atomic_json(status_path, {'status': 'complete', 'phase': 'finished',
                              'evaluation_episodes': len(evaluations)})
    print('\n=== REAL ENGINE PERFORMANCE SUMMARY ===',flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    print('Saved results to:',output,flush=True)
    print('Evaluation decision trace:', output/'evaluation_steps.csv', flush=True)
    print('NOTE: All policies reload the same saved baseline; episode seeds do NOT '
          'guarantee independent game start states. Interpret confidence accordingly.',flush=True)

if __name__=='__main__': main()
