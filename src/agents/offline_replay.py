"""Historical training-only replay. Old logs store post-action states, not masks.
Conservative one-action bootstrap (behavior-supported Q update, SARSA-like
when only one demonstrated next action is known); no guessed legal actions.
"""
import json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from rewards.integrated import rescale_v2_components


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_transitions(run, catalog, baseline, nominal_ticks=1024):
    run=Path(run); cfg=json.loads((run/'configuration.json').read_text())
    if cfg['catalog_sha256']!=sha(catalog) or (baseline is not None and cfg['baseline_sha256']!=sha(baseline)):
        raise ValueError('Replay baseline or action catalog hash differs')
    if cfg['mode']!='scenario_native' or cfg['reward_scheme'] not in ('integrated_magnitude_v2','integrated_magnitude_v3') or cfg['ticks']!=nominal_ticks:
        raise ValueError('Replay requires compatible 1024-tick integrated training (no mixed action horizons)')
    names=[a['name'] for a in cfg['actions']]; initial_loan=json.loads((run/'baseline_reference.json').read_text())['signature'][4]
    raw=[json.loads(line) for line in (run/'training_steps.jsonl').read_text().splitlines() if line.strip()]
    q_attempts={r['attempt'] for r in json.loads((run/'q_training.json').read_text())}
    ppo_committed=json.loads((run/'ppo_checkpoint_progress.json').read_text())
    rows=[r for r in raw if (r['phase']=='q' and r['attempt'] in q_attempts) or (r['phase']=='ppo' and r['attempt']==ppo_committed['attempt'] and r['step']<=ppo_committed['committed_timesteps'])]
    counts=Counter(rows=len(raw),committed_rows=len(rows),excluded_uncommitted=len(raw)-len(rows)); out=[]
    def ok(r):
        return (r['phase'] in ('q','ppo') and isinstance(r['action_index'],int) and 0<=r['action_index']<len(names)
                and names[r['action_index']]==r['action'] and len(r['observation'])==22
                and np.isfinite(r['observation']).all())
    def consecutive(a,b):
        return (a['phase']==b['phase'] and a['attempt']==b['attempt'] and b['step']==a['step']+1
                and not (a['terminated'] or a['truncated']) and 0<b['ticks']-a['ticks']<=2*nominal_ticks)
    for i in range(1,len(rows)):
        prev,r=rows[i-1],rows[i]
        if not (ok(prev) and ok(r) and consecutive(prev,r)):
            counts['boundary_or_invalid']+=1;continue
        if r.get('error') or not r.get('executed'):
            counts['failed_action']+=1;continue
        ticks=r['ticks']-prev['ticks']; done=bool(r['terminated']); mask=np.zeros(len(names),dtype=bool)
        if not done:
            # A successful subsequent action demonstrates legality at this specific state.
            # No bootstrapping into unobserved actions from old logs.
            if i+1>=len(rows) or not ok(rows[i+1]) or not consecutive(r,rows[i+1]) or rows[i+1].get('error') or not rows[i+1].get('executed'):
                counts['missing_supported_next_action']+=1;continue
            mask[rows[i+1]['action_index']]=True
        components=r['reward_components']; reward=float(r['reward'])
        if cfg['reward_scheme']=='integrated_magnitude_v2':
            new=rescale_v2_components(components,prev['loan_raw'],r['loan_raw'],initial_loan,ticks)
            reward+=sum(new.values())-sum(components.values())
        if not np.isfinite(reward): counts['invalid_reward']+=1;continue
        out.append((np.asarray(prev['observation'],np.float32),r['action_index'],reward,np.asarray(r['observation'],np.float32),done,mask,ticks))
    counts['accepted']=len(out)
    if not out:raise ValueError('No compatible historical transitions')
    return out,{**dict(counts),"baseline_bytes_verified":baseline is not None,"expected_baseline_sha256":cfg["baseline_sha256"]}


def warmstart(agent, transitions, passes=4, seed=42):
    rng=np.random.default_rng(seed)
    for _ in range(passes):
        for i in rng.permutation(len(transitions)):
            obs,a,r,nxt,done,mask,ticks=transitions[i]
            agent.update(obs,a,r,nxt,done,next_mask=mask,gamma=.9975**(ticks/1024))
    return len(transitions)*passes
