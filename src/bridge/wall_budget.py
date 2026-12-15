"""Cooperative wall-clock budget: preserve committed artifacts on stop."""
import os
import time

def check_wall_budget():
    deadline=os.environ.get('OPENRCT2_RL_DEADLINE_EPOCH')
    if deadline and time.time() >= float(deadline)-180:
        raise TimeoutError('Wall-clock budget reached (3-minute cleanup reserve). Completed checkpoints and evaluations preserved; interrupted episode is incomplete.')
