"""Replay-trained Double DQN extension, no extra live training episodes.
Historical targets restricted to demonstrated next actions; current live masks
are recorded. Conservative behavior-support regularizer discourages extrapolation.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MaskedDQN:
    def __init__(self,n_actions,seed=42):
        torch.manual_seed(seed); self.rng=np.random.default_rng(seed)
        self.net=nn.Sequential(nn.Linear(22,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,n_actions))
        self.target=nn.Sequential(nn.Linear(22,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,n_actions))
        self.target.load_state_dict(self.net.state_dict());self.opt=torch.optim.Adam(self.net.parameters(),lr=3e-4)
        self.n_actions=n_actions
    def train(self,data,steps=1000,batch=64):
        if not data: raise ValueError('Empty replay dataset')
        torch.set_num_threads(2)
        loss_log=[]
        for step in range(steps):
            rows=[data[i] for i in self.rng.integers(0,len(data),size=min(batch,len(data)))]
            obs,a,r,nxt,done,mask,ticks=zip(*rows)
            x=torch.tensor(np.asarray(obs),dtype=torch.float32);nx=torch.tensor(np.asarray(nxt),dtype=torch.float32)
            act=torch.tensor(a,dtype=torch.long); rewards=torch.tensor(r,dtype=torch.float32)
            mask=torch.tensor(np.asarray(mask),dtype=torch.bool); terminal=torch.tensor(done,dtype=torch.bool)
            # Terminal rows have no valid successor: dummy action only for tensor indexing.
            mask[terminal,0]=True
            if not mask.any(dim=1).all():raise ValueError('Nonterminal row has no supported legal successor')
            with torch.no_grad():
                best=self.net(nx).masked_fill(~mask,-torch.inf).argmax(1)
                boot=self.target(nx).gather(1,best[:,None]).squeeze(1)
                y=rewards+torch.tensor(.9975**(np.asarray(ticks)/1024),dtype=torch.float32)*boot*(~terminal)
            all_q=self.net(x); q=all_q.gather(1,act[:,None]).squeeze(1)
            # Conservative regularizer over all outputs; no imputed historical masks.
            loss=F.smooth_l1_loss(q,y)+.1*(torch.logsumexp(all_q,dim=1)-q).mean()
            self.opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),10);self.opt.step()
            if step%100==0:self.target.load_state_dict(self.net.state_dict());loss_log.append(float(loss.detach()))
        return loss_log
    def act(self,obs,mask):
        with torch.no_grad():
            q=self.net(torch.tensor(obs,dtype=torch.float32)).numpy()
        return int(np.argmax(np.where(mask,q,-np.inf)))
    def save(self,path):
        import os
        tmp=path.with_suffix('.tmp');torch.save(self.net.state_dict(),tmp);os.replace(tmp,path)
