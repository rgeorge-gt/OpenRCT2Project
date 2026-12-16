"""Tabular Q-learning with explicit discretization; compatible with fixed Discrete actions."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class QConfig:
    alpha: float = 0.15
    gamma: float = 0.99
    epsilon: float = 0.2
    supported_only: bool = False

class TabularQAgent:
    def __init__(self, n_actions: int, obs_dim: int, config: QConfig | None = None,
                 seed: int = 42):
        self.config = config or QConfig()
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.q: dict[tuple[int,...], np.ndarray] = {}
        self.visits = {}
        self.rng = np.random.default_rng(seed)
        # Thirteen-field economic-v2 observation, plus nine-field legacy test support.
        # Retrain prior policies after any action or observation schema change.
        if obs_dim not in (9, 13, 17, 22):
            raise ValueError('Update discretization for changed observations')
        # Nonuniform bins around the Crazy Castle starting state and target.
        # Still retain 13 inputs; collapse slowly changing dimensions more heavily.
        self.edges = [(-10, 0, 10, 30), (.6, .8), (.1, .2, .4, 1.0),
                      (.55, 170/255, .8), (.1, .3), (.01,), (50, 100, 150, 200),
                      (.4, .8), (.25, .5, .75)]
        if obs_dim == 17:
            # Coarse native state: deliberately ignore redundant/raw history dimensions.
            self.edges = [(.05,.2),(.6,),(.2,.5,1.),(),(),(),(),(),(.5,),(),(),(),(),(.3,.7),(),(),()]
        if obs_dim == 22:
            # Compact, coarse joint state; leave correlated features to PPO.
            self.edges=[(0.,.1),(.6,),(.2,.6),(),(),(),(),(),(.5,),(),(),(),(),(.3,.7),(.15,),(),(.01,),(.01,),(.01,),(),(0.,),()]
        if obs_dim == 13:
            self.edges += [(.15, .3), (.05, .15), (.1, .3), (-.5, 0, .5)]

    def key(self, obs):
        if len(obs) != self.obs_dim:
            raise ValueError('Unexpected observation dimension')
        return tuple(int(np.searchsorted(edges, x, side='right'))
                     for x, edges in zip(obs, self.edges))

    def _values(self, key):
        return self.q.setdefault(key, np.zeros(self.n_actions, dtype=float))

    def act(self, obs, mask=None, training=True):
        allowed = np.flatnonzero(mask if mask is not None else
                                 np.ones(self.n_actions, dtype=bool))
        if len(allowed) == 0:
            raise RuntimeError('No legal actions available')
        if training and self.rng.random() < self.config.epsilon:
            return int(self.rng.choice(allowed))
        key = self.key(obs)
        values = self._values(key) if training else self.q.get(key, np.zeros(self.n_actions))
        if self.config.supported_only:
            visited=self.visits.get(key,np.zeros(self.n_actions,dtype=int))
            supported=allowed[visited[allowed]>0]
            if len(supported): allowed=supported
            else: return int(self.rng.choice(allowed))
        best = allowed[values[allowed] == np.max(values[allowed])]
        # Avoid defaulting to action zero during training for every unseen state.
        return int(self.rng.choice(best) if training or self.config.supported_only else best[0])

    def update(self, obs, action, reward, next_obs, done, next_mask=None, gamma=None):
        key=self.key(obs)
        self.visits.setdefault(key,np.zeros(self.n_actions,dtype=np.int64))[action]+=1
        old = self._values(key)
        next_vals = self._values(self.key(next_obs))
        if done:
            bootstrap = 0.0
        else:
            valid = np.flatnonzero(next_mask if next_mask is not None else
                                   np.ones(self.n_actions, dtype=bool))
            bootstrap = float(np.max(next_vals[valid])) if len(valid) else 0.0
        old[action] += self.config.alpha * (
            reward + (self.config.gamma if gamma is None else gamma) * bootstrap - old[action])
