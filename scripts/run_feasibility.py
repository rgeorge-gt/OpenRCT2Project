#!/usr/bin/env python3
"""Run scripted capability tests on protected native baseline; no RL training."""
import argparse, csv, fcntl, hashlib, json, os, sys, time
from collections import Counter
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agents.feasibility import FeasibilityPolicy
from agents.run_artifacts import atomic_json, atomic_csv
from bridge.wall_budget import check_wall_budget
from env.openrct2_env import OpenRCT2Env


def metrics(s):
    r=s['rides']; staff=Counter(x['staff_type'] for x in s['finance']['staff'])
    return dict(ticks=s['ticks'],months_elapsed=s['date']['monthsElapsed'],guests=s['guests'],rating=s['rating'],cash_raw=s['cash'],loan_raw=s['bank_loan'],debt_adjusted_cash_raw=s['cash']-s['bank_loan'],guest_capacity=s.get('suggested_guest_maximum'),happiness=s['guest_happiness']['mean_happiness'],unhappy_fraction=s['guest_happiness']['unhappy_fraction'],attractions=len(r),open_rides=sum(x['classification']=='ride' and x['status']=='open' for x in r),open_services=sum(x['classification']!='ride' and x['status']=='open' for x in r),handymen=staff['handyman'],mechanics=staff['mechanic'],native_status=s['scenario_status'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profiles',nargs='+',choices=['growth','balanced'],default=['growth','balanced'])
    p.add_argument('--budget-hours',type=float,default=4);p.add_argument('--finance-store',default=None)
    p.add_argument('--ticks',type=int,default=1024,choices=[1024,2048]);p.add_argument('--seed',type=int,default=1042)
    args=p.parse_args();assert 0<args.budget_hours<=8,'Budget must be >0 and <=8 hours'
    os.environ.pop('OPENRCT2_RL_FAST_BINARY',None);os.environ.pop('OPENRCT2_RL_FAST_MARKER',None)
    os.environ['OPENRCT2_RL_GEOMETRY_CACHE']='1';os.environ['OPENRCT2_RL_TILE_BATCH']='16'
    os.environ['OPENRCT2_RL_DEADLINE_EPOCH']=str(time.time()+args.budget_hours*3600)
    cat=ROOT/'config/actions_integrated_v2.json'; args.output.mkdir(parents=True,exist_ok=False)
    lock=(Path.home()/'.openrct2_rl_experiment.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic_json(args.output/'configuration.json',dict(profiles=args.profiles,baseline=str(args.baseline),baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),catalog_sha256=hashlib.sha256(cat.read_bytes()).hexdigest(),ticks=args.ticks,seed=args.seed,wall_budget_hours=args.budget_hours,controller='scripted (not RL)',goal={'guests':1500,'rating':600},near_goal={'guests':1200,'rating':600}))
    results=[];reference={};started=time.monotonic(); current=None
    try:
        for profile in args.profiles:
            check_wall_budget(); current=profile
            atomic_json(args.output/'run_status.json',{'status':'running','profile':profile,'completed':len(results)})
            policy=FeasibilityPolicy(profile); e=OpenRCT2Env(args.baseline,cat,max_steps=ceil(524288/args.ticks)+8,ticks_per_step=args.ticks,strict_actions=False,mode='scenario_native',reward_scheme='integrated_magnitude_v3',finance_store=args.finance_store,profile_resets=True,baseline_reference=reference)
            folder=args.output/profile;folder.mkdir();count=Counter();errors=0;profit=0;ret=0.; rows=[];milestones=[]; peak=0;peak_cap=0;last_month=-1; t0=time.monotonic();near=False
            try:
                obs,initial=e.reset(seed=args.seed); start=metrics(e.last_snapshot);peak=start['guests'];peak_cap=start['guest_capacity'] or 0
                atomic_json(folder/'baseline.json',{'metrics':start,'snapshot':e.last_snapshot,'construction_warnings':initial['construction_warnings']})
                print('BASELINE',profile,start,flush=True)
                with (folder/'decisions.jsonl').open('w',buffering=1) as trace:
                    while True:
                        mask=e.get_action_mask(); action=policy.choose(e,mask)
                        if not mask[action]:raise RuntimeError('Controller selected masked action')
                        spec=e._resolved_specs[action]; before=metrics(e.last_snapshot)
                        obs,reward,terminated,truncated,info=e.step(action)
                        s=e.last_snapshot; after=metrics(s); policy.record(spec,info,s)
                        count[spec.name]+=1;errors+=bool(info['action_error']);profit+=info.get('operating_profit_delta_raw') or 0;ret+=reward
                        peak=max(peak,after['guests']);peak_cap=max(peak_cap,after['guest_capacity'] or 0)
                        near=near or (after['guests']>=1200 and after['rating']>=600)
                        legal_counts=Counter(a.kind for i,a in enumerate(e._resolved_specs) if info['action_mask'][i])
                        row=dict(profile=profile,decision=e.steps,action=spec.name,action_kind=spec.kind,reason=policy.why,action_error=info['action_error'],executed=info['action_executed'],action_result=info['action_result'],action_args=spec.args,before=before,after=after,operating_profit_delta_raw=info.get('operating_profit_delta_raw'),cumulative_operating_profit_raw=profit,reward=reward,cumulative_reward=ret,ledger_delta=info.get('finance_ledger_delta_raw'),legal_next_by_kind=dict(legal_counts),reward_components=info.get('reward_details',{}).get('components'),runtime=info['runtime_timing'])
                        trace.write(json.dumps(row,default=str)+'\n');trace.flush()
                        rows.append(dict(decision=e.steps,action=spec.name,reason=policy.why,error=info['action_error'],**after,cumulative_operating_profit_raw=profit,cumulative_reward=ret,legal_flat_builds=legal_counts['flat_ride_build'],legal_stall_builds=legal_counts['stall_build']))
                        if after['months_elapsed']!=last_month or terminated:
                            last_month=after['months_elapsed'];milestones.append({'decision':e.steps,'metrics':after,'operating_profit_raw':profit,'rides':s['rides'],'maintenance':s['finance']['maintenance_rides'],'staff':s['finance']['staff'],'legal_actions_by_kind':dict(legal_counts),'construction_warnings':e._construction_warnings,'ledger':s['finance']['ledger']}); atomic_json(folder/'monthly_snapshots.json',milestones)
                            atomic_csv(folder/'decisions.csv',rows)
                            print('MONTH',profile,after['months_elapsed'],'guests',after['guests'],'rating',after['rating'],'capacity',after['guest_capacity'],'cash',after['cash_raw'],'debt',after['loan_raw'],'open rides',after['open_rides'],'operating profit',profit,'errors',errors,flush=True)
                        if terminated or truncated:break
                result=dict(profile=profile,native_status=after['native_status'],scenario_success=after['native_status']=='completed',near_goal_final=after['guests']>=1200 and after['rating']>=600,near_goal_observed=near,peak_guests=peak,peak_native_suggested_capacity=peak_cap,**{f'final_{k}':v for k,v in after.items()},decisions=e.steps,action_errors=errors,operating_profit_raw=profit,reward=ret,action_counts=dict(count),wall_seconds=round(time.monotonic()-t0,2))
                atomic_csv(folder/'decisions.csv',rows);atomic_json(folder/'summary.json',result);results.append(result);atomic_json(args.output/'summary.json',results)
                print('RESULT',json.dumps(result),flush=True)
                # A native win proves existence. No need to spend another hour unless wanted.
                if result['scenario_success']:
                    print('Native victory demonstrated; skipping remaining feasibility candidate(s).',flush=True);break
            finally:
                if rows:atomic_csv(folder/'decisions.csv',rows)
                e.close()
        atomic_json(args.output/'run_status.json',{'status':'complete','completed':len(results),'elapsed_seconds':time.monotonic()-started,'native_victory_demonstrated':any(r['scenario_success'] for r in results),'near_goal_demonstrated':any(r['near_goal_final'] for r in results)})
    except BaseException as exc:
        atomic_json(args.output/'run_status.json',{'status':'interrupted' if isinstance(exc,(KeyboardInterrupt,TimeoutError)) else 'failed','profile':current,'completed':len(results),'error':str(exc),'elapsed_seconds':time.monotonic()-started});raise
    finally:lock.close()
    print('Saved feasibility evidence:',args.output,flush=True)

if __name__=='__main__':main()
