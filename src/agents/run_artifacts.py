"""Atomic checkpoints for the sequential real-engine experiment runner."""
from pathlib import Path
import json
import csv
import os
import numpy as np
from dataclasses import asdict


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def atomic_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save_q(path, agent, records):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    states = list(agent.q)
    with tmp.open('wb') as f:
        np.savez_compressed(f,
            states=np.asarray(states, dtype=np.int32).reshape(-1, agent.obs_dim),
            values=np.asarray([agent.q[k] for k in states], dtype=np.float64).reshape(-1, agent.n_actions),
            visits=np.asarray([agent.visits.get(k,np.zeros(agent.n_actions,dtype=np.int64)) for k in states],dtype=np.int64).reshape(-1,agent.n_actions),
            metadata=json.dumps({'schema': 'crazy-castle-q-v3', 'edges': agent.edges,
                                 'config': asdict(agent.config), 'rng': agent.rng.bit_generator.state,
                                 'records': records}))
    os.replace(tmp, path)


def load_q(path, agent):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data['metadata'].item())
        if meta['schema'] != 'crazy-castle-q-v3' or meta['edges'] != [list(e) for e in agent.edges]:
            raise RuntimeError('Incompatible Q checkpoint discretization')
        if data['states'].shape[1] != agent.obs_dim or data['values'].shape != (len(data['states']), agent.n_actions):
            raise RuntimeError('Incompatible Q checkpoint shape')
        agent.q = {tuple(k): v.copy() for k, v in zip(data['states'], data['values'])}
        agent.visits = {tuple(k):v.copy() for k,v in zip(data['states'],data['visits'])} if 'visits' in data else {}
        for k, v in meta['config'].items():
            setattr(agent.config, k, v)
        agent.rng.bit_generator.state = meta['rng']
        return meta['records']


def save_ppo(path, model):
    path = Path(path)
    tmp = path.with_name(path.stem + '.tmp.zip')
    model.save(str(tmp))
    os.replace(tmp, path)
