"""Train Q-learning in the REAL OpenRCT2 engine; never runs on import.

Only a verified catalog is permitted by default. This is a development runner,
not evidence of full-scenario success without long-horizon experiments.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from env.openrct2_env import OpenRCT2Env
from agents.q_learning import TabularQAgent
from gameplay.catalog import read_catalog

BASE=Path.home()/'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',default=str(BASE))
    p.add_argument('--catalog',default=str(ROOT/'config/actions.json'))
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--ticks',type=int,default=1024)
    p.add_argument('--allow-unverified',action='store_true')
    args=p.parse_args()
    specs=read_catalog(args.catalog)
    unverified=[s.name for s in specs if s.enabled and not s.tested]
    if unverified and not args.allow_unverified:
        raise RuntimeError('Enable only tested actions or pass --allow-unverified: '+str(unverified))
    env=OpenRCT2Env(args.baseline,args.catalog, max_steps=args.steps,
                     ticks_per_step=args.ticks, strict_actions=True)
    agent=TabularQAgent(env.action_space.n, env.observation_space.shape[0])
    logs=[]
    try:
        for ep in range(args.episodes):
            obs, info=env.reset(seed=42+ep)
            total=0.0
            for t in range(args.steps):
                mask=env.get_action_mask()
                action=agent.act(obs,mask=mask)
                nxt,reward,terminated,truncated,info=env.step(action)
                agent.update(obs,action,reward,nxt,terminated or truncated,
                             next_mask=env.get_action_mask())
                total+=reward;obs=nxt
                if terminated or truncated:break
            logs.append({'episode':ep,'return':total,'steps':t+1,
                         'status':info['scenario_status'],'success':info['scenario_success']})
            print(logs[-1], flush=True)
    finally:
        env.close()
    target=ROOT/'results/q_learning_summary.json'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(logs,indent=2))
    print('Saved', target)

if __name__=='__main__':main()
