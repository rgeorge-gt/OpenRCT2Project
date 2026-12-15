"""Small native read-only ride records for the integrated runner.

The normal bridge's full Ride serialization can exceed a megabyte and fail to
parse. The integrated telemetry plugin provides a compact paused snapshot and
an isolated loopback-only live reader for post-action checks. No game mutations
are available through this reader. Transport failure is never 'ride absent'.
"""
from __future__ import annotations
import json
import socket
from weakref import WeakKeyDictionary

PORT = 20142
MAX_FRAME = 32768
_SESSIONS = WeakKeyDictionary()


class NativeTransportError(RuntimeError):
    """The game connection failed; do not treat it as an illegal action."""


def is_transport_error(exc):
    """Recognize framing/socket failures even if a planner wrapped them."""
    seen=set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc,(NativeTransportError,json.JSONDecodeError,UnicodeError,ConnectionError,TimeoutError,OSError)):
            return True
        exc=exc.__cause__ or exc.__context__
    return False


class RideReadError(NativeTransportError):
    """Native ride telemetry cannot be trusted; stop instead of guessing."""


def validate_row(row, expected_id=None):
    if (not isinstance(row, dict) or type(row.get('id')) is not int
            or row['id'] < 0 or (expected_id is not None and row['id'] != expected_id)
            or not isinstance(row.get('name'), str)
            or type(row.get('type')) is not int
            or row.get('classification') not in ('ride', 'stall', 'facility')
            or row.get('status') not in ('open', 'closed', 'testing', 'simulating')
            or not isinstance(row.get('price'), list)
            or any(type(p) is not int for p in row['price'])
            or not isinstance(row.get('stations'), list)
            or any(not isinstance(s, dict) for s in row['stations'])
            or any(type(row.get(k)) not in (int, float) for k in ('totalCustomers', 'totalProfit'))):
        raise RideReadError(f'Invalid compact native ride record for ID {expected_id}')
    return row


def validate_reader(value):
    if (not isinstance(value, dict) or value.get('protocol') != 1
            or value.get('port') != PORT or not isinstance(value.get('session'), str)
            or not 8 <= len(value['session']) <= 128):
        raise RideReadError('Missing compact ride reader; reinstall the v0.5.1 integrated telemetry plugin')
    return value


def register_reader(game, reader, rows):
    reader = validate_reader(reader)
    previous = _SESSIONS.get(game)
    if previous is not None and previous['session'] != reader['session']:
        raise RideReadError('Compact ride reader session changed within the same game')
    _SESSIONS[game] = dict(reader)
    # Native map.rides is authoritative, including sparse/reused IDs.
    from .ride_index import set_known_ride_ids
    set_known_ride_ids(game, rows.keys())


def has_reader(game):
    return game in _SESSIONS


def read_live(game, ride_id):
    reader = _SESSIONS[game]
    request = {'session': reader['session'], 'id': ride_id}
    try:
        with socket.create_connection(('127.0.0.1', reader['port']), timeout=5) as sock:
            sock.settimeout(10)
            sock.sendall(json.dumps(request, ensure_ascii=True).encode('ascii') + b'\n')
            with sock.makefile('rb') as stream:
                frame = stream.readline(MAX_FRAME + 1)
        if not frame.endswith(b'\n') or len(frame) > MAX_FRAME:
            raise RideReadError('Compact native ride response incomplete or oversized')
        data = json.loads(frame)
        if (not isinstance(data, dict) or data.get('session') != reader['session']
                or data.get('id') != ride_id or data.get('ok') is not True):
            raise RideReadError(f'Compact native ride reader rejected ID {ride_id}: {str(data)[:240]}')
        if 'ride' not in data:
            raise RideReadError('Compact native ride response omitted result')
        return None if data['ride'] is None else validate_row(data['ride'], ride_id)
    except (OSError, ValueError) as exc:
        raise RideReadError(f'Compact native ride lookup failed for ID {ride_id}: {exc}') from exc
