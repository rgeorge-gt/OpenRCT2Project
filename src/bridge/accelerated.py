"""Native speed control, with optional locally built headless scheduler.

No clock writes, outcome changes or skipped updates. Actual clock deltas are
measured. Only the integrated experiment opts into this module.
"""
from contextlib import contextmanager
from pathlib import Path
import os
from time import perf_counter
from .timing import get_elapsed_ticks


def set_native_speed(game, speed):
    if speed not in (1, 2, 3, 4):
        raise ValueError('Only normal player speeds 1..4 are permitted')
    response = game.execute('gamesetspeed', {'speed': speed})
    if not response.get('success'):
        raise RuntimeError(f'Native speed action rejected: {response}')


@contextmanager
def fast_window():
    # Native optional scheduler reads this per-process marker; stock engine ignores it.
    marker = os.environ.get('OPENRCT2_RL_FAST_MARKER')
    path = Path(marker) if marker else None
    if path:
        path.touch(exist_ok=False)
    try:
        yield
    finally:
        if path:
            path.unlink(missing_ok=True)


def advance_native(game, requested_ticks, *, scheduler=False):
    if requested_ticks < 2:
        raise ValueError('Need at least two ticks')
    if not game.get_status()['payload']['paused']:
        raise RuntimeError('Expected paused game before stepping')
    before = get_elapsed_ticks(game)
    # Socket timeout is 5s in pyrct2.launch; use longer timeout for long native
    # steps even when the bridge sends progress heartbeats.
    sock = getattr(getattr(game, '_connection', None), '_socket', None)
    if sock is not None:
        sock.settimeout(300.0)
    if scheduler:
        set_native_speed(game, 1)
    else:
        set_native_speed(game, 4)
    try:
        with fast_window():
            # The observed bridge has +1 tick behavior. At higher speed measure
            # rather than assume exact equality; allow at most one 8-tick batch.
            result = game.advance_ticks(requested_ticks - 1)
        if not result.get('success'):
            raise RuntimeError(f'Advance rejected: {result}')
        after = get_elapsed_ticks(game)
        actual = after - before
        if not game.get_status()['payload']['paused']:
            raise RuntimeError('Advance did not pause the engine')
        if actual != requested_ticks:
            status = game.execute('scenario.status')
            terminal = status.get('success') and status.get('payload') in ('completed','failed')
            tolerance = 1 if scheduler else 8
            if not (0 < actual and (abs(actual-requested_ticks) <= tolerance or terminal)):
                raise RuntimeError(f'Native advance mismatch: requested {requested_ticks}, got {actual}')
        return actual
    finally:
        if not scheduler:
            set_native_speed(game, 1)


def launch_integrated(rct2, baseline):
    """Override binary for this launch only; leave installed app/config untouched."""
    from .ndjson_transport import install_utf8_transport
    install_utf8_transport()
    binary=os.environ.get('OPENRCT2_RL_FAST_BINARY')
    if not binary:
        return rct2.launch(baseline,headless=True,start_paused=True)
    from pyrct2 import launcher
    original=launcher.load_config
    def config():
        value=original()
        return {**value,'openrct2_path':binary}
    launcher.load_config=config
    try:
        return rct2.launch(baseline,headless=True,start_paused=True)
    finally:
        launcher.load_config=original
