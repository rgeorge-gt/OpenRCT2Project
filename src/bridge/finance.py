"""Read-only local finance exporter adapter; never infer profit from park cash.

OpenRCT2's official `park.getMonthlyExpenditure(type)` is accessible in the
scripting plugin, not in the user's existing bridge state endpoints. The
bundled plugin exports signed monthly ledger values plus staff/ride metadata to
`plugin.store.json`. This adapter checks recency, schema and value types.
"""
from __future__ import annotations
import json
import math
from time import monotonic, sleep
from pathlib import Path

EXPORT_KEY = 'openrct2.rl_economic_telemetry.v1'
CATEGORIES = (
    'ride_construction', 'ride_runningcosts', 'land_purchase', 'landscaping',
    'park_entrance_tickets', 'park_ride_tickets', 'shop_sales', 'shop_stock',
    'food_drink_sales', 'food_drink_stock', 'wages', 'marketing', 'research', 'interest',
)
# A management-accounting metric, not bank balance / net cash / official scenario score.
OPERATING_CATEGORIES = (
    'ride_runningcosts', 'park_entrance_tickets', 'park_ride_tickets',
    'shop_sales', 'shop_stock', 'food_drink_sales', 'food_drink_stock',
    'wages', 'marketing', 'research',
)


def default_store() -> Path:
    return Path.home() / 'Library/Application Support/OpenRCT2/plugin.store.json'


def get_export_payload(data: dict) -> dict | None:
    """Read OpenRCT2's dotted sharedStorage key as nested JSON namespaces.

    context.sharedStorage.set('openrct2.rl_economic_telemetry.v1', payload)
    is persisted by OpenRCT2 as {"openrct2": {"rl_economic_telemetry": {"v1": payload}}}.
    Flat keys are also accepted for compatibility with older offline fixtures.
    """
    if not isinstance(data, dict):
        raise RuntimeError('plugin.store.json must be a JSON object')
    node = data.get(EXPORT_KEY)
    if isinstance(node, dict):
        return node
    node = data
    for part in EXPORT_KEY.split('.'):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node if isinstance(node, dict) else None


def parse_export(data: dict, expected_ticks: int, *, max_lag: int = 32, require_guest_summary=False, require_compact_rides=False) -> dict:
    """Fail closed if exporter is absent, malformed or behind the game clock."""
    value = get_export_payload(data)
    if not isinstance(value, dict) or value.get('schema') != 1:
        raise RuntimeError('Missing RL finance plugin export. Install plugins/rl_economic_telemetry.js')
    if value.get('error'):
        raise RuntimeError(f'Finance exporter error: {value["error"]}')
    ticks = value.get('ticks')
    if type(ticks) is not int or not (0 <= expected_ticks - ticks <= max_lag):
        raise RuntimeError(f'Finance exporter stale: game tick={expected_ticks}, export tick={ticks}')
    if type(value.get('month')) is not int:
        raise RuntimeError('Finance exporter missing native month identifier')
    ledger = value.get('cumulative')
    if not isinstance(ledger, dict):
        raise RuntimeError('Finance exporter missing cumulative monthly ledger')
    validated = {}
    for key in CATEGORIES:
        x = ledger.get(key)
        if type(x) not in (int, float) or not math.isfinite(x):
            raise RuntimeError(f'Invalid native finance value for {key}: {x!r}')
        validated[key] = float(x)
    # Native monthly records carry both a current-month and a completed-month
    # history; this cumulative field must be nondecreasing by calendar months
    # only if the player earns a profit. Negative expense categories are valid.
    staff = value.get('staff')
    rides = value.get('rides')
    if not isinstance(staff, list) or not isinstance(rides, dict):
        raise RuntimeError('Finance exporter missing staff/ride snapshot')
    for member in staff:
        if (not isinstance(member, dict) or type(member.get('id')) is not int
                or member.get('staff_type') not in ('handyman','mechanic','security','entertainer')):
            raise RuntimeError(f'Invalid staff exporter record: {member!r}')
    for ride_id, detail in rides.items():
        if not str(ride_id).isdigit() or not isinstance(detail, dict):
            raise RuntimeError('Invalid exported maintenance ride record')
    guest = value.get('guest_summary')
    if require_guest_summary:
        if not isinstance(guest,dict) or type(guest.get('sample_size')) is not int or guest['sample_size'] < 0:
            raise RuntimeError('Install integrated telemetry plugin; missing guest summary')
        if guest['sample_size'] and (not isinstance(guest.get('mean_happiness'),(int,float)) or not 0 <= guest['mean_happiness'] <= 255 or not isinstance(guest.get('unhappy_fraction'),(int,float)) or not 0 <= guest['unhappy_fraction'] <= 1):
            raise RuntimeError('Invalid native guest summary')
    compact = {}
    if require_compact_rides:
        from .compact_rides import validate_reader, validate_row
        reader = validate_reader(value.get('ride_reader'))
        for ride_id, detail in rides.items():
            rid = int(ride_id)
            if rid in compact:
                raise RuntimeError('Duplicate native ride ID in compact export')
            compact[rid] = validate_row(detail, rid)
    return {'ticks': ticks, 'month': value['month'], 'ledger': validated,
            **({'compact_rides':compact, 'ride_reader':reader} if require_compact_rides else {}),
            **({'guest_summary':guest} if require_guest_summary else {}),
            'operating_total_raw': sum(validated[k] for k in OPERATING_CATEGORIES),
            'staff': staff, 'maintenance_rides': rides,
            'entrance_fee_allowed': value.get('entrance_fee_allowed') is True}


def read_export(expected_ticks: int, path: str | Path | None = None, *,
                not_before_ns: int | None = None, max_lag: int = 32,
                timeout_s: float = 3.0, poll_s: float = 0.1, require_guest_summary=False, require_compact_rides=False) -> dict:
    """Retry transient file/clock lag while paused; never advance or invent data."""
    store = Path(path).expanduser() if path is not None else default_store()
    if timeout_s < 0 or poll_s <= 0:
        raise ValueError('Invalid telemetry retry configuration')
    deadline = monotonic() + timeout_s
    while True:
        try:
            if not store.is_file():
                raise RuntimeError(f'OpenRCT2 telemetry store not found: {store}')
            before = store.stat()
            if not_before_ns is not None and before.st_mtime_ns < not_before_ns:
                raise RuntimeError('Finance exporter has not published since the game launched')
            data = json.loads(store.read_text(encoding='utf-8'))
            after = store.stat()
            if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
                raise RuntimeError('Finance store changed during read')
            return parse_export(data, expected_ticks, max_lag=max_lag, require_guest_summary=require_guest_summary, require_compact_rides=require_compact_rides)
        except (RuntimeError, ValueError, OSError) as exc:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise RuntimeError(f'Finance telemetry unavailable at tick {expected_ticks} '
                                   f'after {timeout_s:g}s: {exc}') from exc
            sleep(min(poll_s, remaining))


def operating_change(before: dict, after: dict) -> dict:
    """Financial operating result between two native, tick-aligned snapshots."""
    delta = {k: after['ledger'][k] - before['ledger'][k] for k in CATEGORIES}
    return {'categories_raw': delta,
            'operating_profit_raw': sum(delta[k] for k in OPERATING_CATEGORIES),
            'excluded_capital_raw': sum(delta[k] for k in ('ride_construction','land_purchase','landscaping')),
            'excluded_interest_raw': delta['interest']}
