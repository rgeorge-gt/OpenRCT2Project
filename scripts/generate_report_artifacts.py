#!/usr/bin/env python3
"""Export report evidence from real native-run artifacts; works on partial runs.

Never treats interrupted or training episodes as evaluation results. The output
is external to the source tree. matplotlib is optional (CSV and Markdown work
without it). Re-run after the experiment to replace the report tables/figures.
"""
import argparse, csv, json, statistics
from pathlib import Path
from collections import Counter, defaultdict

def read_json(path,default):
    return json.loads(path.read_text()) if path.is_file() else default

def read_csv(path):
    if not path.is_file():return []
    with path.open(newline='') as f:return list(csv.DictReader(f))

def write_csv(path, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def mean(rows,key):
    a=[float(r[key]) for r in rows if r.get(key) not in ('',None)]
    return round(statistics.mean(a),4) if a else None

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args()
    run=a.run.resolve(); config=read_json(run/'configuration.json',None)
    if config is None:p.error('Run configuration not found')
    out=run/'report_artifacts';out.mkdir(exist_ok=True)
    status=read_json(run/'run_status.json',{});pre=read_json(run/'integrated_preflight.json',{})
    q=read_json(run/'q_training.json',[]);ppo=read_json(run/'ppo_training.json',[])
    rows=read_csv(run/'evaluation.csv');steps=read_csv(run/'evaluation_steps.csv');groups=defaultdict(list)
    for r in rows:groups[r['policy']].append(r)
    summary=[]
    for policy,rs in groups.items():
        row={'policy':policy,'completed_evaluations':len(rs),'wins':sum(r['status']=='completed' for r in rs),'failures':sum(r['status']=='failed' for r in rs)}
        for k in ('guests_final','rating_final','happiness_final','cash_change_raw','loan_change_raw','debt_adjusted_cash_change_raw','operating_profit_raw','return','rides_built','shops_built','rides_demolished','shops_demolished','action_errors'):row[k]=mean(rs,k)
        summary.append(row)
    write_csv(out/'policy_comparison.csv',summary)
    frequencies=Counter((r['policy'],r.get('action_kind',''),r['action'],bool(r.get('action_error'))) for r in steps)
    write_csv(out/'evaluation_action_frequencies.csv',[dict(policy=k[0],kind=k[1],action=k[2],rejected=k[3],count=v) for k,v in sorted(frequencies.items())])
    reward=defaultdict(Counter);finance=defaultdict(Counter)
    for r in steps:
        reward[r['policy']].update(json.loads(r['reward_components']))
        if r.get('finance_ledger_delta_raw'):finance[r['policy']].update(json.loads(r['finance_ledger_delta_raw']))
    write_csv(out/'evaluation_reward_components.csv',[dict(policy=k,component=c,total=v) for k,rs in reward.items() for c,v in rs.items()])
    write_csv(out/'evaluation_finance_components.csv',[dict(policy=k,component=c,total=v) for k,rs in finance.items() for c,v in rs.items()])
    if config.get('run_schema')==8:
        write_csv(out/'q_curriculum_training.csv',q)
        diagnostics=[r for r in steps if r['policy']=='masked_ppo' and r.get('ppo_wait_probability') not in ('',None)]
        write_csv(out/'ppo_policy_diagnostics.csv',[{'decision':r['decision'],'wait_probability':r['ppo_wait_probability'],'entropy':r['ppo_entropy'],'legal_actions':r['legal_actions'],'action':r['action']} for r in diagnostics])
    trace=[];q_attempts={r.get('attempt') for r in q};ppo_committed=read_json(run/'ppo_checkpoint_progress.json',{}).get('committed_timesteps',0)
    if (run/'training_steps.jsonl').is_file():
        for line in (run/'training_steps.jsonl').read_text().splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue # torn final append is not evidence
            if r['phase']=='q' and r['attempt'] in q_attempts:trace.append(r)
            elif r['phase']=='ppo' and r['step']<=ppo_committed:trace.append(r)
    # Latest committed PPO timestep wins on restart. Q attempts are tied to completed Q records.
    committed={ (r['phase'],r['attempt'] if r['phase']=='q' else '',r['step']):r for r in trace }
    counts=Counter((r['phase'],r['action_kind'],r['action'],bool(r.get('error'))) for r in committed.values())
    write_csv(out/'training_action_frequencies.csv',[dict(phase=k[0],kind=k[1],action=k[2],rejected=k[3],count=v) for k,v in sorted(counts.items())])
    lines=['# Native scenario results', '',f"Run status: **{status.get('status','unknown')}** ({status.get('phase','unknown')}).",f"Reward: `{config.get('reward_scheme')}`; ticks/decision: {config.get('ticks')}; configured actions: {len(config.get('actions',[]))}.",f"Q episodes saved: {len(q)}; PPO completed episode records: {len(ppo)}; PPO committed timesteps: {ppo_committed}.",f"Preflight: {pre.get('passed','not yet recorded')}; initial measured ticks/sec: {pre.get('native_ticks_per_second','not recorded')}.",'','Only completed evaluation episodes appear below. Training outcomes are not held-out evaluations. Same baseline does not establish independent game RNG seeds.','']
    if summary:
        lines+=['| Policy | N | Wins | Guests | Rating | Cash change (raw) | Operating profit (raw) | Return |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in summary:lines.append('| '+' | '.join(str(r[k]) for k in ('policy','completed_evaluations','wins','guests_final','rating_final','cash_change_raw','operating_profit_raw','return'))+' |')
    else:lines.append('No completed comparative evaluations are available yet. Do not infer final policy rankings.')
    lines+=['','## Training records','',f"Q-learning terminal outcomes: {dict(Counter(r.get('scenario_status') for r in q))}.",f"PPO terminal outcomes: {dict(Counter(r.get('scenario_status') for r in ppo))}.",'PPO interruption restarts from a fresh native park; partial trajectory data are not equivalent to a full episode.','']
    if config.get('run_schema')==8:
        lines+=['Curriculum episodes are training truncations, not official scenario losses. Q and DQN use archived training experience; PPO uses fresh on-policy rollouts after optional supervised initialization. The six older policy definitions are retained, with new strategic and optional DQN policies.','']
    (out/'results_for_report.md').write_text('\n'.join(lines)+'\n')
    try:import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    except ImportError:print('matplotlib unavailable; CSV and Markdown generated');return
    if summary:
        fig,ax=plt.subplots(figsize=(8,4.5));ax.barh([r['policy'] for r in summary],[r['guests_final'] for r in summary]);ax.axvline(1500,ls='--',label='Scenario target');ax.set(xlabel='Mean final guests',title='Native scenario evaluation');ax.legend();fig.tight_layout();fig.savefig(out/'final_guests.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4.5));ax.barh([r['policy'] for r in summary],[r['operating_profit_raw'] for r in summary]);ax.axvline(0,color='black',lw=.8);ax.set(xlabel='Mean operating profit (raw units)',title='Operating performance');fig.tight_layout();fig.savefig(out/'operating_profit.png',dpi=180);plt.close(fig)
    if steps:
        for metric,label in [('guests','Guests'),('rating','Park rating'),('cash_raw','Cash (raw units)'),('bank_loan_raw','Outstanding loan (raw units)')]:
            fig,ax=plt.subplots(figsize=(8,4.5)); series=defaultdict(list)
            for r in steps:series[(r['policy'],r['eval_episode'])].append(r)
            for (policy,ep),rs in series.items():
                x0=float(rs[0]['ticks']);ax.plot([(float(r['ticks'])-x0)/16384 for r in rs],[float(r[metric]) for r in rs],label=f'{policy} {ep}')
            if metric=='guests':ax.axhline(1500,ls='--',color='black')
            if metric=='rating':ax.axhline(600,ls='--',color='black')
            ax.set(xlabel='In-game months since first decision',ylabel=label,title=f'{label} over the native scenario');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/f'trajectory_{metric}.png',dpi=180);plt.close(fig)
    print('Report artifacts:',out)
if __name__=='__main__':main()
