"""Supervised initialization on successful heuristic-guided Q actions only.
Not PPO replay; PPO rollouts after this are fresh and on-policy. Candidate
heuristic is not assumed expert. Limit supervised weight via a few epochs.
"""
import json
import numpy as np
import torch


def warmstart_ppo(model,path,epochs=3):
    rows=[]
    for line in path.read_text().splitlines():
        r=json.loads(line)
        if r.get('phase')=='q' and r.get('action_source')=='heuristic' and not r.get('error') and r.get('executed') and 'before_mask' in r:
            a=r['action_index']; m=r['before_mask']; o=r['before_observation']
            if m[a] and len(o)==22:rows.append((o,m,a))
    # Avoid calling a wait-only dataset an expert demonstration.
    nonwait=[r for r in rows if r[2]!=0]; waits=[r for r in rows if r[2]==0]
    rng=np.random.default_rng(42)
    if len(waits)>len(nonwait): waits=[waits[i] for i in rng.choice(len(waits),len(nonwait),replace=False)]
    rows=nonwait+waits
    if len(rows)<8:return {'used':0,'reason':'too few successful non-wait heuristic labels'}
    losses=[];policy=model.policy; policy.set_training_mode(True)
    opt=policy.optimizer
    for _ in range(epochs):
        for start in range(0,len(rows),64):
            # Shuffle once per epoch, below.
            if start==0:order=rng.permutation(len(rows))
            selected=[rows[i] for i in order[start:start+64]];o,m,a=zip(*selected)
            x=torch.as_tensor(np.asarray(o),device=policy.device,dtype=torch.float32)
            actions=torch.as_tensor(a,device=policy.device,dtype=torch.long)
            _,logprob,_=policy.evaluate_actions(x,actions,action_masks=np.asarray(m,dtype=bool))
            loss=-logprob.mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),.5);opt.step()
            losses.append(float(loss.detach().cpu()))
    return {'used':len(rows),'nonwait':len(nonwait),'epochs':epochs,'mean_cross_entropy':float(np.mean(losses)), 'method':'supervised candidate heuristic initialization; not historical PPO updates'}
