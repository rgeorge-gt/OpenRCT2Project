#!/usr/bin/env python3
"""v0.9.0: full native teacher, guided strategic Double DQN, checkpointed evaluations."""
import argparse, fcntl, hashlib, json, os, sys, time, traceback
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from agents.guest_aware import GuestAwareController, MODES, DIAGNOSTICS, diagnostics, shape_reward
from agents.strategic_dqn_v090 import StrategicDQN
from agents.run_artifacts import atomic_json,atomic_csv
from env.guest_aware_env import GuestAwareEnv
from bridge.wall_budget import check_wall_budget


def metrics(s):
    d=diagnostics(s);staff=Counter(x['staff_type'] for x in s['finance']['staff']);rides=s['rides']
    return dict(ticks=s['ticks'],month=s['date']['monthsElapsed'],guests=s['guests'],rating=s['rating'],cash_raw=s['cash'],loan_raw=s['bank_loan'],debt_adjusted_cash_raw=s['cash']-s['bank_loan'],capacity=s.get('suggested_guest_maximum') or 0,attractions=len(rides),open_rides=sum(x['classification']=='ride' and x['status']=='open' for x in rides),open_services=sum(x['classification']!='ride' and x['status']=='open' for x in rides),happiness=s['guest_happiness']['mean_happiness'],unhappy_fraction=s['guest_happiness']['unhappy_fraction'],handymen=staff['handyman'],mechanics=staff['mechanic'],security=staff['security'],litter_swept=sum(x.get('litter_swept') or 0 for x in s['finance']['staff']),bins_emptied=sum(x.get('bins_emptied') or 0 for x in s['finance']['staff']),native_status=s['scenario_status'],**{k:d['rates'][k] for k in DIAGNOSTICS})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--budget-hours',type=float,default=8);p.add_argument('--train-episodes',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--finance-store',default=None);args=p.parse_args()
    if not 0<args.budget_hours<=8 or not 1<=args.train_episodes<=6:raise ValueError('Budget >0 and <=8 h; training episodes 1–6')
    os.environ.pop('OPENRCT2_RL_FAST_BINARY',None);os.environ.pop('OPENRCT2_RL_FAST_MARKER',None)
    os.environ.update(OPENRCT2_RL_GEOMETRY_CACHE='1',OPENRCT2_RL_TILE_BATCH='16',OPENRCT2_RL_GUEST_TARGETING='1')
    deadline=time.time()+args.budget_hours*3600;os.environ['OPENRCT2_RL_DEADLINE_EPOCH']=str(deadline)
    cat=ROOT/'config/actions_integrated_v2.json';args.output.mkdir(parents=True,exist_ok=False)
    lock=(Path.home()/'.openrct2_rl_experiment.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=dict(version='0.9.0',baseline=str(args.baseline),baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),catalog_sha256=hashlib.sha256(cat.read_bytes()).hexdigest(),native_templates=92,ticks_per_native_decision=1024,macro_decisions=4,modes=MODES,guest_features=DIAGNOSTICS,strategic_observation_dim=51,agent='hierarchical masked Double DQN',reward='integrated_magnitude_v3 + rating buffer, attendance schedule, distress, functional ride floor',budget_hours=args.budget_hours,max_training_episodes=args.train_episodes,seed=args.seed,teacher_data='new scripted full episode; healthy segments only for imitation/replay',evaluation='greedy high-level mode, same constrained controller; seed 1042; same baseline; descriptive not independent')
    atomic_json(args.output/'configuration.json',cfg)
    model=None;demos=[];results=[];reference={};durations=[];current=None;train_count=0;last_eval=0;started=time.monotonic()
    def state(status,**kw):atomic_json(args.output/'run_status.json',dict(status=status,phase=current,completed_training=train_count,last_evaluated_training_episode=last_eval,elapsed_seconds=round(time.monotonic()-started,2),**kw))
    def checkpoint(name):
        if model is not None:model.save(args.output/name,dict(configuration=cfg,completed_training=train_count,phase=current))
    def episode(label,phase,number=0):
        nonlocal model,current
        current=label;state('running');folder=args.output/label;folder.mkdir();e=GuestAwareEnv(args.baseline,cat,max_steps=516,ticks_per_step=1024,strict_actions=False,mode='scenario_native',reward_scheme='integrated_magnitude_v3',finance_store=args.finance_store,profile_resets=True,baseline_reference=reference)
        policy=GuestAwareController();rows=[];monthly=[];counts=Counter();sources=Counter();modes=Counter();executed_modes=Counter();reward_total=base_total=profit=0.;errors=0;peak=0;peak_cap=0;near=False;good_rating_ticks=0;last_month=-1;macro=0;steps=0;staff_verified=False;t0=time.monotonic();m=None
        try:
            _,_=e.reset(seed=1042 if phase!='train' else args.seed+number);start=metrics(e.last_snapshot);m=start;peak=start['guests'];peak_cap=start['capacity'];x=e.strategic_observation(policy)
            if len(e.specs)!=92 or len(x)!=51:raise RuntimeError(f'Unexpected catalog/observation shape {len(e.specs)}/{len(x)}')
            if model is None:model=StrategicDQN(len(x),len(MODES),args.seed)
            atomic_json(folder/'baseline.json',dict(metrics=start,snapshot=e.last_snapshot));print('BASELINE',label,json.dumps(start),flush=True)
            with (folder/'decisions.jsonl').open('w',buffering=1) as trace,(folder/'strategic_transitions.jsonl').open('w',buffering=1) as macrotrace:
                while not e.done:
                    check_wall_budget();x=e.strategic_observation(policy);mask=policy.available_modes(e);teacher=policy.teacher_mode(e)
                    if phase=='teacher':action,source=teacher,'scripted'
                    elif phase=='train':action,source=model.choose(x,mask,teacher,number)
                    else:action,source=model.greedy(x,mask),'greedy'
                    sources[source]+=1;modes[MODES[action]]+=1;macro+=1;macro_reward=0.;macro_discount=1.;macro_before=m.copy();done=False
                    for _ in range(4):
                        check_wall_budget();before=e.last_snapshot;bm=metrics(before);i=policy.choose(e,action);spec=e._resolved_specs[i];legal=e.get_action_mask()
                        if not legal[i]:raise RuntimeError('Strategic controller selected illegal native action')
                        _,base,terminated,truncated,info=e.step(i);after=e.last_snapshot;m=metrics(after);policy.record(spec,info,after)
                        # Live regression gate: staff hired through the corrected native action must sweep/empty bins.
                        if spec.kind=='staff_hire' and spec.args.get('staff_type')=='handyman' and info.get('action_executed') and not info.get('action_error'):
                            old={x['id'] for x in before['finance']['staff']};new=[x for x in after['finance']['staff'] if x['id'] not in old and x['staff_type']=='handyman']
                            if not new or any(type(x.get('orders')) is not int or x['orders']&5!=5 for x in new):raise RuntimeError(f'Handyman cleaning orders native postcondition failed: {new}')
                            if not staff_verified:print('HANDYMAN CLEANING VERIFIED',new,flush=True);staff_verified=True
                        reward,components=shape_reward(before,after,base,info['ticks_advanced']);reward_total+=reward;base_total+=base;profit+=info.get('operating_profit_delta_raw') or 0;errors+=bool(info['action_error']);steps+=1;counts[spec.name]+=1;executed_modes[policy.mode]+=1
                        macro_reward+=macro_discount*reward;macro_discount*=.9975;peak=max(peak,m['guests']);peak_cap=max(peak_cap,m['capacity']);near=near or (m['guests']>=1200 and m['rating']>=600)
                        if m['rating']>=600:good_rating_ticks+=info['ticks_advanced']
                        rec=dict(decision=steps,macro=macro,requested_mode=MODES[action],executed_mode=policy.mode,source=source,action=spec.name,action_kind=spec.kind,action_args=spec.args,reason=policy.why,error=info['action_error'],executed=info['action_executed'],action_result=info['action_result'],before=bm,after=m,guest_diagnostics=diagnostics(after),v3_reward=base,shaped_reward=reward,shaping=components,base_reward_components=info['reward_details'].get('components'),ledger_delta=info['finance_ledger_delta_raw'],operating_profit_raw=profit,staff=after['finance']['staff'],runtime=info['runtime_timing'])
                        trace.write(json.dumps(rec,default=str)+'\n');trace.flush()
                        rows.append(dict(decision=steps,macro=macro,requested_mode=MODES[action],executed_mode=policy.mode,source=source,action=spec.name,reason=policy.why,error=info['action_error'],v3_reward=base,shaped_reward=reward,cumulative_reward=reward_total,operating_profit_raw=profit,**m))
                        if m['month']!=last_month or terminated:
                            last_month=m['month'];monthly.append(dict(decision=steps,metrics=m,guest_diagnostics=diagnostics(after),staff=after['finance']['staff'],rides=after['rides'],maintenance=after['finance']['maintenance_rides'],ledger=after['finance']['ledger'],operating_profit_raw=profit,action_counts=dict(counts),construction_warnings=e._construction_warnings));atomic_json(folder/'monthly_snapshots.json',monthly);atomic_csv(folder/'decisions.csv',rows)
                            top=sorted(((k,m[k]) for k in DIAGNOSTICS),key=lambda x:-x[1])[:5];print('MONTH',label,m['month'],'guests',m['guests'],'rating',m['rating'],'capacity',m['capacity'],'cash',m['cash_raw'],'debt',m['loan_raw'],'profit',round(profit,1),'swept',m['litter_swept'],'top',[(k,round(v,3)) for k,v in top], 'errors',errors,flush=True)
                        done=terminated or truncated
                        if done:break
                    if done:y=x.copy();nextmask=[True]+[False]*(len(MODES)-1)
                    else:y=e.strategic_observation(policy);nextmask=policy.available_modes(e)
                    # Admit only stable, non-destructive, low-distress teacher windows; never label a failed whole run as expert.
                    healthy=(phase=='teacher' and macro_before['rating']>=700 and m['rating']>=700 and m['guests']>=macro_before['guests']-5 and m['loan_raw']<=180000 and m['cash_raw']>=0 and m['open_rides']>=3 and max(m[k] for k in ('hungry','thirsty','toilet','cleanliness','navigation','leaving'))<.20 and not done)
                    if healthy:demos.append((x.copy(),action,np.asarray(mask,dtype=bool)));model.add(x,action,macro_reward/20,y,done,nextmask,macro_discount)
                    loss=None
                    if phase=='train':model.add(x,action,macro_reward/20,y,done,nextmask,macro_discount);loss=model.update()
                    macrotrace.write(json.dumps(dict(macro=macro,observation=x.tolist(),requested_mode=MODES[action],mask=mask,source=source,discounted_reward=macro_reward,next_observation=y.tolist(),next_mask=nextmask,done=bool(done),discount=macro_discount,healthy_demo=bool(healthy),td_loss=loss))+'\n');macrotrace.flush()
                    if phase=='train' and macro%16==0:checkpoint('latest_checkpoint.pt');print('TRAIN',label,'macro',macro,'updates',model.updates,'replay',len(model.replay),'return',round(reward_total,2),flush=True)
                    if done:break
            result=dict(policy=label,phase=phase,training_episode=number,scenario_success=m['native_status']=='completed',native_status=m['native_status'],near_goal_final=m['guests']>=1200 and m['rating']>=600,near_goal_observed=near,peak_guests=peak,peak_capacity=peak_cap,**{f'final_{k}':v for k,v in m.items()},steps=steps,macro_decisions=macro,good_rating_ticks=good_rating_ticks,action_errors=errors,operating_profit_raw=profit,v3_reward=base_total,shaped_reward=reward_total,action_counts=dict(counts),mode_counts=dict(modes),executed_mode_counts=dict(executed_modes),action_sources=dict(sources),handyman_orders_verified=staff_verified,wall_seconds=round(time.monotonic()-t0,2))
            atomic_json(folder/'summary.json',result);results.append(result);atomic_json(args.output/'summary.json',results);atomic_csv(args.output/'policy_comparison.csv',[{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in results]);durations.append(result['wall_seconds']);print('RESULT',json.dumps(result),flush=True);return result
        finally:
            if rows:atomic_csv(folder/'decisions.csv',rows)
            e.close()
    try:
        teacher=episode('complaint_controller','teacher');updates=model.warmstart(demos);atomic_json(args.output/'demonstration_audit.json',dict(healthy_windows=len(demos),imitation_updates=updates,teacher_native_success=teacher['scenario_success'],teacher_near_goal=teacher['near_goal_final']));checkpoint('teacher_initialized.pt');print('DEMONSTRATIONS',len(demos),'imitation updates',updates,flush=True)
        # Estimate using actual observed wall times, not the optimistic native-only speed.
        def reserve():return max(2200,max(durations)*1.45)+180
        for n in range(1,args.train_episodes+1):
            if deadline-time.time()<2*reserve():
                print('Budget gate: insufficient time for another training episode plus evaluation.',flush=True);break
            episode(f'train_{n:02d}','train',n);train_count=n;checkpoint(f'agent_after_{n:02d}.pt');state('running')
            # Get a completed learned evaluation as early as possible; always evaluate final trained checkpoint too.
            if n==1 or n==args.train_episodes or deadline-time.time()<3*reserve():
                if deadline-time.time()>=reserve():
                    episode(f'learned_after_{n:02d}','evaluation',n);last_eval=n;state('running')
                if deadline-time.time()<2*reserve():break
        if train_count and last_eval!=train_count and deadline-time.time()>=reserve():
            episode(f'learned_after_{train_count:02d}','evaluation',train_count);last_eval=train_count
        state('complete' if train_count and last_eval==train_count else 'partial_budget',completed_episodes=len(results),native_victory_demonstrated=any(r['scenario_success'] for r in results),learned_victory_demonstrated=any(r['scenario_success'] and r['phase']=='evaluation' for r in results))
    except BaseException as exc:
        checkpoint('interrupted_checkpoint.pt');state('interrupted' if isinstance(exc,(TimeoutError,KeyboardInterrupt)) else 'failed',error=str(exc),completed_episodes=len(results));raise
    finally:
        lock.close()
    print('Saved v0.9.0 results:',args.output,flush=True)

if __name__=='__main__':main()
