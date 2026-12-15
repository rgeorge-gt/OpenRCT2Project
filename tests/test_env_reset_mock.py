"""Exercise real Gymnasium reset logic using mocked external engine interfaces.

This test deliberately does not claim that a local Mac/OpenRCT2 reset has been
validated: it checks Python control flow without a running game.
"""
from __future__ import annotations
import importlib.util
import sys
import types
from pathlib import Path


def test_one_game_process_per_episode_and_new_game_on_reset(tmp_path, monkeypatch):
    game_instances = []

    class FakeGame:
        def __init__(self):
            self.ticks = len(game_instances)  # realistic startup clock jitter
            self.was_closed = False
        def get_status(self):
            return {'payload': {'paused': True}}
        def close(self):
            self.was_closed = True

    class FakeRCT2:
        @staticmethod
        def launch(path, headless, start_paused):
            game = FakeGame()
            game_instances.append(game)
            return game

    fake_gym = types.ModuleType('gymnasium')
    class Env:
        def reset(self, *, seed=None, options=None):
            return None
    class Discrete:
        def __init__(self, n): self.n = n
        def contains(self, x): return type(x) is int and 0 <= x < self.n
    class Box:
        def __init__(self, **kw): self.shape = kw['shape']
    fake_gym.Env = Env
    fake_gym.spaces = types.SimpleNamespace(Discrete=Discrete, Box=Box)
    pyrct2 = types.ModuleType('pyrct2')
    client = types.ModuleType('pyrct2.client')
    client.RCT2 = FakeRCT2
    monkeypatch.setitem(sys.modules, 'gymnasium', fake_gym)
    monkeypatch.setitem(sys.modules, 'pyrct2', pyrct2)
    monkeypatch.setitem(sys.modules, 'pyrct2.client', client)
    file = Path(__file__).resolve().parents[1]/'src/env/openrct2_env.py'
    spec = importlib.util.spec_from_file_location('_test_openrct2_env', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    from gameplay.catalog import ActionSpec
    monkeypatch.setattr(module, 'read_catalog', lambda path: [ActionSpec('wait','wait'), ActionSpec('other','wait')])
    monkeypatch.setattr(module, 'verify_bridge', lambda g: None)
    monkeypatch.setattr(module, 'resolve_dynamic_construction', lambda g, s: (list(s), {}))
    monkeypatch.setattr(module, 'legal_mask', lambda g, s, snapshot=None: [True, True])
    monkeypatch.setattr(module, 'dispatch', lambda g, spec, snapshot=None: {})
    monkeypatch.setattr(module, 'advance_exact_ticks', lambda g, n: (setattr(g, 'ticks', g.ticks + n) or n))
    monkeypatch.setattr(module, 'goal_status', lambda goal, metrics: {})
    monkeypatch.setattr(module, 'calculate_reward', lambda *args: (0.0, {}))

    def snapshot(game, *, scenario_static=None):
        return {
            'cash': 123, 'bank_loan': 0, 'rating': 700, 'guests': 140,
            'entrance_fee': 0, 'rides': [], 'ticks': game.ticks,
            'scenario_status': 'inProgress', 'scenario_name': 'Crazy Castle',
            'scenario_objective': {'type': 'guestsBy', 'guests': 1500},
            'guest_happiness': {'mean_happiness': 190, 'unhappy_fraction': 0.1,
                                'sample_size': 140},
        }
    monkeypatch.setattr(module, 'park_snapshot', snapshot)

    save = tmp_path/'baseline.park'
    save.write_bytes(b'placeholder')
    env = module.OpenRCT2Env(save, tmp_path/'catalog.json', ticks_per_step=64,
                              max_steps=3, mode='scenario_4y')
    try:
        _, first_info = env.reset()
        assert len(game_instances) == 1
        assert first_info['reset_diagnostics']['strategy'] == 'restart_from_baseline'
        env.step(0)
        env.step(0)
        assert len(game_instances) == 1  # No restart between decisions
        _, second_info = env.reset()
        assert len(game_instances) == 2  # Another episode gets a fresh game
        assert game_instances[0].was_closed is True
        assert game_instances[1].was_closed is False
        assert second_info['reset_diagnostics']['launch_count'] == 2
        assert second_info['reset_diagnostics']['startup_tick_offset'] == 1
        # Strict counters still fail, with bounded fresh-launch retries.
        import pytest
        def changed_snapshot(game, *, scenario_static=None):
            result = snapshot(game, scenario_static=scenario_static)
            result['cash'] += 1
            return result
        monkeypatch.setattr(module, 'park_snapshot', changed_snapshot)
        with pytest.raises(module.BaselineResetMismatch):
            env.reset()
        assert len(game_instances) == 5
        assert all(g.was_closed for g in game_instances)
    finally:
        env.close()
    assert game_instances[-1].was_closed is True
