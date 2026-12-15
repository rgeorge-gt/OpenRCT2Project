"""Opt-in PPO runner. Stable-Baselines3 PPO is reused as a dependency."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from env.openrct2_env import OpenRCT2Env
from agents.ppo import create_ppo
from gameplay.catalog import read_catalog
BASE=Path.home()/'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',default=str(BASE))
    p.add_argument('--catalog',default=str(ROOT/'config/actions.json'))
    p.add_argument('--timesteps',type=int,default=256)
    p.add_argument('--allow-unverified',action='store_true')
    args=p.parse_args()
    unverified=[s.name for s in read_catalog(args.catalog) if s.enabled and not s.tested]
    if unverified and not args.allow_unverified:
        raise RuntimeError('Enable only verified actions; unverified: '+str(unverified))
    env=OpenRCT2Env(args.baseline,args.catalog,max_steps=8,
                     strict_actions=False)
    try:
        model=create_ppo(env, n_steps=64, batch_size=32)
        model.learn(total_timesteps=args.timesteps)
        dest=ROOT/'results/ppo_model.zip'
        dest.parent.mkdir(exist_ok=True)
        model.save(str(dest))
        print('Saved',dest)
    finally:
        env.close()

if __name__=='__main__':main()
