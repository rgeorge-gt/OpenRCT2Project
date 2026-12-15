"""Evaluate baseline policies under identical saved-park initial conditions."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from env.openrct2_env import OpenRCT2Env
from agents.heuristics import wait_policy, random_legal_policy, price_first_policy
BASE=Path.home()/'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',default=str(BASE))
    p.add_argument('--catalog',default=str(ROOT/'config/actions.json'))
    p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--steps',type=int,default=8)
    args=p.parse_args()
    env=OpenRCT2Env(args.baseline,args.catalog,max_steps=args.steps)
    rng=np.random.default_rng(42)
    policies={'wait':wait_policy,'random_legal':lambda e:random_legal_policy(e,rng),
              'price_first':price_first_policy}
    records=[]
    try:
        for policy_name,policy in policies.items():
            for ep in range(args.episodes):
                obs,initial=env.reset(seed=42+ep)
                total=0
                for t in range(args.steps):
                    choice=policy(env)
                    obs,reward,terminated,truncated,info=env.step(choice)
                    total+=reward
                    if terminated or truncated:break
                records.append({'policy':policy_name,'episode':ep,'return':total,
                                'status':info['scenario_status'],
                                'success':info['scenario_success'],
                                'last_guests_delta':info['guests_delta'],
                                'final_happiness':info['happiness_after']})
                print(records[-1], flush=True)
    finally:env.close()
    output=ROOT/'results/policy_evaluation.csv'
    output.parent.mkdir(exist_ok=True)
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    print('Saved',output)
if __name__=='__main__':main()
