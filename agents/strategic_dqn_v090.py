"""Small CPU Double DQN over strategic modes, not individual game actions."""
from collections import deque
import random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class StrategicDQN:
    def __init__(self,obs_dim,n_modes,seed=42):
        self.rng=random.Random(seed);torch.manual_seed(seed);torch.set_num_threads(2)
        self.obs_dim=obs_dim;self.n_modes=n_modes
        self.online=nn.Sequential(nn.Linear(obs_dim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,n_modes))
        self.target=nn.Sequential(nn.Linear(obs_dim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,n_modes))
        self.target.load_state_dict(self.online.state_dict());self.opt=torch.optim.Adam(self.online.parameters(),lr=3e-4)
        self.replay=deque(maxlen=20000);self.updates=0

    def greedy(self,x,mask):
        with torch.no_grad():
            q=self.online(torch.as_tensor(x,dtype=torch.float32)).masked_fill(~torch.as_tensor(mask,dtype=torch.bool),-torch.inf)
            return int(q.argmax().item())

    def choose(self,x,mask,teacher,episode):
        guide=max(.12,.50-.10*episode);epsilon=max(.10,.28-.05*episode);v=self.rng.random()
        if v<guide:return teacher,'guided'
        if v<guide+epsilon:return self.rng.choice([i for i,b in enumerate(mask) if b]),'exploration'
        return self.greedy(x,mask),'learned'

    def add(self,x,a,r,y,done,mask,discount):
        self.replay.append((np.asarray(x,dtype=np.float32).copy(),int(a),float(r),np.asarray(y,dtype=np.float32).copy(),bool(done),np.asarray(mask,dtype=bool).copy(),float(discount)))

    def warmstart(self,demos,steps=100):
        # Only selected healthy demonstration windows. No historical missing-field imputation.
        if len(demos)<8:return 0
        for _ in range(steps):
            b=self.rng.sample(demos,min(32,len(demos)))
            x=torch.as_tensor(np.stack([v[0] for v in b]));a=torch.as_tensor([v[1] for v in b],dtype=torch.long)
            mask=torch.as_tensor(np.stack([v[2] for v in b]),dtype=torch.bool)
            loss=F.cross_entropy(self.online(x).masked_fill(~mask,-1e9),a)
            self.opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.);self.opt.step()
        self.target.load_state_dict(self.online.state_dict());return steps

    def update(self):
        if len(self.replay)<32:return None
        b=self.rng.sample(list(self.replay),32)
        x,a,r,y,done,m,discount=zip(*b)
        x=torch.as_tensor(np.stack(x));y=torch.as_tensor(np.stack(y));m=torch.as_tensor(np.stack(m),dtype=torch.bool)
        a=torch.as_tensor(a,dtype=torch.long);r=torch.as_tensor(r,dtype=torch.float32);done=torch.as_tensor(done,dtype=torch.bool);discount=torch.as_tensor(discount,dtype=torch.float32)
        with torch.no_grad():
            pick=self.online(y).masked_fill(~m,-torch.inf).argmax(1)
            future=self.target(y).gather(1,pick[:,None]).squeeze(1)
            target=r+(~done)*discount*future
        current=self.online(x).gather(1,a[:,None]).squeeze(1)
        loss=F.smooth_l1_loss(current,target);self.opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.);self.opt.step();self.updates+=1
        if self.updates%32==0:self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())

    def save(self,path,metadata):
        import os
        from pathlib import Path
        p=Path(path);tmp=p.with_suffix('.tmp')
        torch.save(dict(schema='guest-aware-strategic-dqn-v090',obs_dim=self.obs_dim,n_modes=self.n_modes,online=self.online.state_dict(),target=self.target.state_dict(),optimizer=self.opt.state_dict(),updates=self.updates,metadata=metadata),tmp);os.replace(tmp,p)
