#!/usr/bin/env python3
"""Counterfactual reward scoring of saved v2 trajectories, not retraining or new gameplay."""
import argparse,csv,json,sys
from collections import defaultdict,Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rewards.integrated import rescale_v2_components


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cfg=json.loads((a.run/'configuration.json').read_text());assert cfg['reward_scheme']=='integrated_magnitude_v2', 'Expected v2 traces'
    initial_ticks,_,_,_,initial_loan,_=json.loads((a.run/'baseline_reference.json').read_text())['signature']
    groups=defaultdict(list)
    with (a.run/'evaluation_steps.csv').open(newline='') as f:
        for row in csv.DictReader(f):groups[(row['policy'],row['eval_episode'])].append(row)
    initial_by_policy={ (r['policy'],r['eval_episode']):int(r['initial_ticks']) for r in csv.DictReader((a.run/'evaluation.csv').open()) }
    result=[]
    for (policy,episode),rows in groups.items():
        prev_loan=initial_loan; prev_ticks=initial_by_policy[(policy,episode)]; old=0.;new=0.; components=Counter()
        for row in sorted(rows,key=lambda r:int(r['decision'])):
            loan=int(row['bank_loan_raw']);ticks=int(row['ticks']);c=json.loads(row['reward_components']); c3=rescale_v2_components(c,prev_loan,loan,initial_loan,ticks-prev_ticks)
            # preserve the existing error penalty and any other unitemized residual
            old+=float(row['reward']);new+=float(row['reward'])+sum(c3.values())-sum(c.values());components.update(c3);prev_loan,prev_ticks=loan,ticks
        result.append(dict(policy=policy,episode=episode,actual_v2_return=round(old,5),retrospective_v3_score=round(new,5),final_loan_raw=prev_loan,new_borrowing=round(components['new_borrowing'],5),debt_repayment=round(components['debt_repayment'],5),excess_debt_time=round(components['excess_debt_time'],5)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    print('Retrospective scores only, not v3 policy evaluations:',a.output)
if __name__=='__main__':main()
