"""Offline regression tests for reset-safe optimizations."""
from pathlib import Path
from bridge import telemetry


class DummyGame:
    pass


def test_scenario_metadata_is_cached_but_mutable_data_is_requeried(monkeypatch):
    game = DummyGame()
    calls = []
    counter = {'cash': 0}

    def fake_payload(_game, key):
        calls.append(key)
        if key == 'park':
            counter['cash'] += 1
            return {'cash': counter['cash'], 'bankLoan': 0, 'value': 0,
                    'companyValue': 0, 'entranceFee': 0, 'rating': 700}
        values = {
            'guests': [{'isInPark': True, 'happiness': 190}],
            'park.guests': 1,
            'scenario.status': 'inProgress',
            'scenario.objective': {'type': 'guestsBy', 'guests': 1500},
            'scenario.name': 'Crazy Castle',
        }
        return values[key]

    monkeypatch.setattr(telemetry, 'payload', fake_payload)
    monkeypatch.setattr(telemetry, 'get_ride_observations', lambda _: [])
    monkeypatch.setattr(telemetry, 'get_elapsed_ticks', lambda _: 123)

    first = telemetry.park_snapshot(game)
    static = {k: first[k] for k in ('scenario_name', 'scenario_objective')}
    second = telemetry.park_snapshot(game, scenario_static=static)
    assert first['cash'] == 1 and second['cash'] == 2
    assert calls.count('scenario.status') == 2
    assert calls.count('scenario.name') == 1
    assert calls.count('scenario.objective') == 1
    assert second['scenario_name'] == first['scenario_name']


def test_runner_and_profiler_compile():
    root = Path(__file__).resolve().parents[1]
    for name in ('scripts/full_rl_run.py', 'scripts/profile_runtime.py',
                 'src/env/openrct2_env.py'):
        file = root / name
        compile(file.read_text(), str(file), 'exec')


def test_fast_smoke_has_one_4096_tick_episode_and_profiles():
    root = Path(__file__).resolve().parents[1]
    run = (root/'scripts/full_rl_run.py').read_text()
    env = (root/'src/env/openrct2_env.py').read_text()
    assert 'args.steps, args.ticks = 64, 64' in run
    assert 'args.allow_short_smoke = True' in run
    assert 'profile_resets' in env
    assert "'strategy': 'restart_from_baseline'" in env
    assert 'self.close()  # Explicit, reproducible restore' in env
