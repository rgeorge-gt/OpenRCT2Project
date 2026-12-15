"""Masked PPO from sb3-contrib, dependent on an already validated action catalog.

The same legality mask used by tabular Q-learning is supplied to PPO.
This avoids penalizing PPO for selecting actions that Q-learning was barred
from selecting.  The project does not copy PPO training implementation.
"""
def create_ppo(env, seed=42, **kwargs):
    try:
        from sb3_contrib import MaskablePPO
        from sb3_contrib.common.wrappers import ActionMasker
    except ImportError as e:
        raise ImportError('Install optional RL extras: pip install -e ".[rl]"') from e
    wrapped = ActionMasker(env, lambda inner: inner.get_action_mask())
    return MaskablePPO('MlpPolicy', wrapped, seed=seed, verbose=1, **kwargs)
