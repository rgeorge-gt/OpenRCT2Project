"""Legal OpenRCT2 actions via existing pyrct2 and bridge APIs.

This module adds no cheats, debug mutations, or direct writes to outcome variables.
Unvalidated actions are opt-in via the catalog and are tested on disposable saves.
"""
from __future__ import annotations
from contextlib import contextmanager
from typing import Any
from .catalog import ActionSpec
from .construction import spatial_precondition
from bridge.actions import get_ride, set_ride_price, verify_bridge
from bridge.ride_index import read_ride
from bridge.compact_rides import is_transport_error



@contextmanager
def _normal_gameplay(game):
    """Execute native construction while running, without build-in-pause cheat.

    Bridge actions may require an unpaused game; restore the previous pause
    state on both success and failure. This may consume a few game ticks.
    """
    status = game.get_status()
    if not status.get('success') or 'paused' not in status.get('payload', {}):
        raise RuntimeError(f'Cannot determine game pause state: {status}')
    originally_paused = status['payload']['paused']
    if originally_paused:
        game.unpause()
    try:
        yield
    finally:
        if originally_paused:
            game.pause()

def _ok(response: dict, label: str) -> dict:
    if not response.get('success'):
        raise RuntimeError(f'{label} rejected by OpenRCT2: {response}')
    return response


def _int(obj: Any, name: str, lo: int = 0) -> int:
    if type(obj) is not int or obj < lo:
        raise ValueError(f'{name} must be an integer >= {lo}: {obj!r}')
    return obj


def _resolve_object(obj_path: str):
    """Reference an object already present in pyrct2's generated catalog.

    Example: RideObjects.stall.BURGER_BAR. No dynamic code evaluation.
    """
    from pyrct2.objects import RideObjects
    chunks = obj_path.split('.')
    if len(chunks) != 3 or chunks[0] != 'RideObjects':
        raise ValueError('Use a RideObjects.category.NAME reference')
    return getattr(getattr(RideObjects, chunks[1]), chunks[2])


def _tile(value: list[int]):
    from pyrct2.world import Tile
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError('Expected a tile [x, y]')
    return Tile(_int(value[0], 'x'), _int(value[1], 'y'))


STAFF_TYPES = {'handyman': 0, 'mechanic': 1, 'security': 2, 'entertainer': 3}


def _choose_staff(snapshot: dict | None, kind: str, min_remaining: int = 1, *, exclude_orders=None):
    """Select one native staff entity deterministically, never a guessed ID."""
    if snapshot is None or kind not in STAFF_TYPES:
        return None
    members = [r for r in snapshot.get('staff', [])
               if isinstance(r, dict) and r.get('staff_type') == kind
               and type(r.get('id')) is int and r['id'] >= 0]
    if len(members) <= min_remaining:
        return None
    candidates = [r for r in members if exclude_orders is None or r.get('orders') != exclude_orders]
    return sorted(candidates, key=lambda r: r['id'])[-1] if candidates else None


def _target_shop(game, args, snapshot=None, *, require_open=True, ride_rows=None):
    """Pick a shop, never a toilet/facility; optional exact ride_id."""
    from bridge.ride_index import known_ride_ids
    ride_id = args.get('ride_id')
    ids = [ride_id] if type(ride_id) is int else (list(known_ride_ids(game)) if ride_rows is None else sorted(ride_rows))
    slot = _int(args.get('item_slot', 0), 'item_slot')
    if slot not in (0, 1):
        raise ValueError('item_slot must be 0 or 1')
    for candidate in ids:
        ride = read_ride(game, candidate) if ride_rows is None else ride_rows.get(candidate)
        if (ride is None or ride.get('classification') != 'stall'
                or (require_open and ride.get('status') != 'open')):
            continue
        prices = ride.get('price') or []
        if slot < len(prices) and type(prices[slot]) is int and prices[slot] >= 0:
            return ride
    return None


def _ride_extra(snapshot, ride_id):
    return (snapshot or {}).get('maintenance_rides', {}).get(str(ride_id), {})


def legal_mask(game, specs: list[ActionSpec], snapshot: dict | None = None, *, planned=False, recovery_actions=False) -> list[bool]:
    """Conservative eligibility; the native action is still final authority.

    Snapshot is the validated read-only finance plugin's staff/maintenance data.
    A missing exporter masks operations that require those fields.
    """
    requested_ids = sorted({spec.args['ride_id'] for spec in specs
        if spec.enabled and spec.kind in ('ride_price_delta', 'ride_status',
                                          'ride_inspection', 'ride_refurbish', 'ride_demolish', 'shop_demolish', 'facility_status')
        and type(spec.args.get('ride_id')) is int})
    # In the integrated run, the mask uses the same tick-aligned compact
    # native records as the observation. Never serialize full ride objects.
    ride_rows = (snapshot or {}).get('compact_rides') if planned else None
    if planned and ride_rows is None:
        raise RuntimeError('Integrated legality mask requires compact native ride records')
    rides = ({rid: r for rid in requested_ids if (r := read_ride(game, rid)) is not None}
             if ride_rows is None else ride_rows)
    try:
        cash = snapshot['native_cash'] if recovery_actions and snapshot is not None and 'native_cash' in snapshot else _ok(game.execute('park.cash'), 'park.cash')['payload']
    except Exception as exc:
        if planned and is_transport_error(exc): raise
        cash = 0
    park = (snapshot or {}).get("native_park") if recovery_actions else None
    out = []
    for spec in specs:
        if not spec.enabled:
            out.append(False)
            continue
        a, args = spec.kind, spec.args
        if a == 'wait':
            out.append(True)
            continue
        ride_id = args.get('ride_id')
        ride = rides.get(ride_id)
        if a in ('ride_price_delta', 'ride_status', 'ride_inspection', 'ride_refurbish'):
            if ride is None or ride.get('classification') != 'ride':
                out.append(False); continue
        if a in ('ride_demolish','shop_demolish','facility_status'):
            cls = 'ride' if a == 'ride_demolish' else args.get('classification','stall')
            if ride is None or ride.get('classification') != cls or (a == 'facility_status' and ride.get('status') == args.get('status')):
                out.append(False); continue
        if a == 'staff_hire' and args.get('max_staff') is not None:
            if sum(r.get('staff_type') == args.get('staff_type') for r in (snapshot or {}).get('staff',[])) >= args['max_staff']:
                out.append(False); continue
        if a == 'ride_price_delta':
            prices = ride.get('price') or []
            if ride.get('status') != 'open' or not prices or type(prices[0]) is not int:
                out.append(False); continue
            target = max(0, min(int(args.get('max_price_raw', 1000)),
                                prices[0] + int(args['delta_raw'])))
            if target == prices[0]:
                out.append(False); continue
        if a == 'shop_status':
            shop = _target_shop(game, args, snapshot, require_open=False, ride_rows=ride_rows)
            if shop is None or args.get('status') not in ('open', 'closed'):
                out.append(False); continue
            if shop.get('status') == args['status']:
                out.append(False); continue
        if a == 'shop_price_delta':
            shop = _target_shop(game, args, snapshot, ride_rows=ride_rows)
            if shop is None:
                out.append(False); continue
            slot = int(args.get('item_slot', 0))
            current = shop['price'][slot]
            target = max(0, min(int(args.get('max_price_raw', 200)),
                                current + int(args['delta_raw'])))
            if current == target:
                out.append(False); continue
        if a == 'ride_status':
            target = args.get('status')
            if (target not in ('open', 'closed', 'testing')
                    or ride.get('status') == target
                    or target == 'testing' and ride.get('status') != 'closed'):
                out.append(False); continue
        if a == 'ride_inspection':
            extra = _ride_extra(snapshot, ride_id)
            interval = args.get('interval')
            if (type(interval) is not int or interval not in range(7)
                    or extra.get('inspection_interval') is None
                    or extra['inspection_interval'] == interval):
                out.append(False); continue
        if a == 'ride_refurbish':
            extra = _ride_extra(snapshot, ride_id)
            reliability = extra.get('reliability')
            if (type(reliability) not in (int, float)
                    or reliability >= float(args.get('max_reliability', 65))
                    or ride.get('status') != 'closed'):
                out.append(False); continue
        if a == 'staff_fire' and _choose_staff(snapshot, args.get('staff_type', ''),
                                               int(args.get('min_remaining', 1))) is None:
            out.append(False); continue
        if a == 'staff_orders' and _choose_staff(snapshot, args.get('staff_type', ''), 0,
                                                 exclude_orders=args.get('orders')) is None:
            out.append(False); continue
        if a == 'entrance_fee_delta':
            if snapshot is None or not snapshot.get('entrance_fee_allowed', False):
                out.append(False); continue
            result = game.execute('park.entranceFee')
            if not result.get('success') or type(result.get('payload')) is not int:
                out.append(False); continue
            now = result['payload']
            desired = max(0, min(int(args.get('max_fee_raw', 1000)),
                                  now + int(args['delta_raw'])))
            if now == desired:
                out.append(False); continue
        if a in ('loan_repay','loan_borrow','research_funding'):
            if park is None: park = _ok(game.execute('park'), 'park')['payload']
            if a == 'loan_borrow' and park.get('bankLoan',0)+args['amount'] > park.get('maxBankLoan',0):
                out.append(False); continue
            if a == 'research_funding' and park.get('research',{}).get('funding') == args['funding']:
                out.append(False); continue
        if a == 'loan_repay':
            if park is None: park = _ok(game.execute('park'), 'park')['payload']
            if park.get('bankLoan', 0) < args.get('amount', 0):
                out.append(False); continue
        estimated_cost = int(args.get('estimated_cost_raw', 0))
        if a == 'marketing_park' and args.get('weeks') == 2:
            estimated_cost = max(estimated_cost, 7000)
        reserve = int(args.get('cash_reserve_raw', 2000))
        # Negative cash previously masked even borrowing, firing and pricing.
        # Keep explicit investment minima, but permit native non-cost recovery.
        minimum=args.get('min_cash_raw',None if recovery_actions and a in ('loan_borrow','staff_fire','ride_price_delta','shop_price_delta','ride_status','shop_status','facility_status','ride_demolish','shop_demolish','ride_inspection','staff_orders','research_funding','entrance_fee_delta') else 0)
        if ((minimum is not None and cash < minimum)
                or (a in ('marketing_park', 'loan_repay')
                    and cash - estimated_cost - (args.get('amount', 0) if a == 'loan_repay' else 0)
                    < reserve)):
            out.append(False); continue
        if a in ('path_line', 'stall_build', 'flat_ride_build') and not planned:
            if not spatial_precondition(game, a, args):
                out.append(False); continue
        out.append(True)
    return out


def dispatch(game, spec: ActionSpec, snapshot: dict | None = None) -> dict:
    """One legal gameplay action; validates native success and relevant postconditions."""
    verify_bridge(game)
    a, p = spec.kind, spec.args
    if not spec.enabled:
        raise ValueError(f'{spec.name} is disabled')
    if a == 'wait':
        return {'success': True, 'action': spec.name, 'executed': False}
    if a == 'ride_price_delta':
        ride_id = _int(p['ride_id'], 'ride_id')
        ride = get_ride(game, ride_id)
        if ride.get('classification') != 'ride' or ride.get('status') != 'open':
            raise ValueError('Target must be an open attraction')
        current = ride['price'][0]
        target = max(0, min(_int(p.get('max_price_raw', 1000), 'max_price_raw'),
                             current + int(p['delta_raw'])))
        if target == current:
            return {'success': True, 'executed': False, 'price_raw': current}
        return set_ride_price(game, ride_id, target)
    if a == 'shop_status':
        ride = _target_shop(game, p, snapshot, require_open=False)
        if ride is None: raise ValueError('No eligible stall')
        target = p['status']
        if target not in ('open', 'closed'):
            raise ValueError('Only open and closed are available for stalls')
        if target == ride['status']:
            return {'success': True, 'executed': False, 'ride_id': ride['id']}
        _ok(game.execute('ridesetstatus', {'ride':ride['id'],
                  'status': {'closed':0, 'open':1}[target]}), a)
        actual = get_ride(game, ride['id'])['status']
        if actual != target:
            raise RuntimeError(f'Stall status postcondition failed: {actual} != {target}')
        return {'success':True, 'ride_id': ride['id'], 'status': actual}
    if a == 'shop_price_delta':
        ride = _target_shop(game, p, snapshot)
        if ride is None: raise ValueError('No eligible open shop with saleable item')
        slot = _int(p.get('item_slot', 0), 'item_slot')
        now = ride['price'][slot]
        target = max(0, min(_int(p.get('max_price_raw', 200), 'max_price_raw'),
                             now + int(p['delta_raw'])))
        if target == now: return {'success': True, 'executed': False, 'price_raw': now}
        _ok(game.execute('ridesetprice', {'ride': ride['id'], 'price': target,
                                         'isPrimaryPrice': slot == 0}), a)
        updated = get_ride(game, ride['id'])
        if updated['price'][slot] != target:
            raise RuntimeError(f'Native shop price changed unexpectedly: {updated["price"]}')
        return {'success': True, 'ride_id': ride['id'], 'price_raw': target, 'slot': slot}
    if a in ('ride_status','facility_status'):
        target = p['status']
        if target not in ('open', 'closed', 'testing'):
            raise ValueError('Only open, closed and testing are permitted here')
        ride_id = _int(p['ride_id'], 'ride_id')
        _ok(game.execute('ridesetstatus', {'ride': ride_id,
                  'status': {'closed': 0, 'open': 1, 'testing': 2}[target]}), a)
        actual = get_ride(game, ride_id)['status']
        if actual != target:
            raise RuntimeError(f'Ride status postcondition failed: {actual} != {target}')
        return {'success': True, 'ride_id': ride_id, 'status': actual}
    if a == 'ride_inspection':
        ride_id = _int(p['ride_id'], 'ride_id')
        interval = _int(p['interval'], 'interval')
        if interval > 6: raise ValueError('inspection interval must be 0..6')
        # OpenRCT2 v0.5.6 RideSetSetting::inspectionInterval = 5.
        response = _ok(game.execute('ridesetsetting', {'ride': ride_id,
                                                   'setting': 5, 'value': interval}), a)
        # The bridge's per-ride response may not expose inspectionInterval.
        # Verify immediately when it does; otherwise native acceptance is
        # provisional until the finance telemetry exporter refreshes.
        updated = get_ride(game, ride_id)
        actual_interval=updated.get('inspectionInterval',updated.get('inspection_interval'))
        if actual_interval is not None and actual_interval != interval:
            raise RuntimeError('Inspection interval postcondition failed')
        return {**response, 'ride_id': ride_id, 'inspection_interval': interval,
                'postcondition_verified': actual_interval is not None}
    if a == 'ride_refurbish':
        ride_id = _int(p['ride_id'], 'ride_id')
        # RideDemolishArgs modifyType=1 means Renew (normal paid gameplay).
        return _ok(game.execute('ridedemolish', {'ride': ride_id, 'modifyType': 1}), a)
    if a == 'entrance_fee_delta':
        if not (snapshot or {}).get('entrance_fee_allowed', False):
            raise ValueError('Park scenario does not allow entrance fees')
        response = _ok(game.execute('park.entranceFee'), 'park.entranceFee')
        now = response['payload']
        target = max(0, min(int(p.get('max_fee_raw', 1000)), now + int(p['delta_raw'])))
        if target == now: return {'success': True, 'executed': False, 'entrance_fee': now}
        return _ok(game.execute('parksetentrancefee', {'value': target}), a)
    if a == 'staff_hire':
        kind = p['staff_type'].lower()
        if kind not in STAFF_TYPES: raise ValueError(f'Unknown staff_type: {kind}')
        # Native staff order bitmask: sweep=1, water=2, empty bins=4.
        # Handymen with zero orders cannot be assumed to clean.
        orders = 3 if kind == 'mechanic' else 7 if kind == 'handyman' else 0
        return _ok(game.execute('staffhire', {
            'autoPosition': True, 'staffType': STAFF_TYPES[kind],
            'costumeIndex': 0, 'staffOrders': orders
        }), a)
    if a == 'staff_fire':
        target = _choose_staff(snapshot, p.get('staff_type', ''),
                               int(p.get('min_remaining', 1)))
        if target is None: raise ValueError('No removable staff of requested type')
        response = _ok(game.execute('stafffire', {'id': target['id']}), a)
        return {**response, 'staff_id': target['id'], 'staff_type': target['staff_type']}
    if a == 'staff_orders':
        kind = p.get('staff_type')
        orders = _int(p['orders'], 'orders')
        target = _choose_staff(snapshot, kind, 0, exclude_orders=orders)
        if kind != 'mechanic' or orders not in (1, 2, 3):
            raise ValueError('Only mechanic orders 1=inspect, 2=fix, 3=both are supported')
        if target is None: raise ValueError('No eligible mechanic')
        return _ok(game.execute('staffsetorders', {'id': target['id'],
                                                   'staffOrders': orders}), a)
    if a == 'marketing_park':
        return _ok(game.execute('parkmarketing', {
            'type': 4, 'item': 0, 'duration': _int(p['weeks'], 'weeks', 1)
        }), a)
    if a == 'research_funding':
        funding = _int(p['funding'], 'funding')
        if funding > 3: raise ValueError('funding must be 0..3')
        priorities = _int(p['priorities_mask'], 'priorities_mask')
        return _ok(game.execute('parksetresearchfunding', {
            'fundingAmount': funding, 'priorities': priorities
        }), a)
    if a == 'loan_borrow':
        park = _ok(game.execute('park'), 'park')['payload']
        value = park['bankLoan'] + _int(p['amount'], 'amount', 1)
        if value > park['maxBankLoan']: raise ValueError('Loan limit')
        return _ok(game.execute('parksetloan', {'value': value}), a)
    if a == 'loan_repay':
        park = _ok(game.execute('park'), 'park')['payload']
        owed, payment = park['bankLoan'], _int(p['amount'], 'amount', 1)
        if payment > owed: raise ValueError('Requested repayment exceeds remaining loan')
        return _ok(game.execute('parksetloan', {'value': owed - payment}), a)

    if a == 'path_line':
        start, end = _tile(p['start']), _tile(p['end'])
        if start.x != end.x and start.y != end.y:
            raise ValueError('Path line must be cardinal')
        with _normal_gameplay(game):
            if start.x == end.x and start.y == end.y:
                # Upstream pyrct2 places one tile with this method.
                result = game.paths.place(start, queue=bool(p.get('queue', False)))
                return {'success': True, 'tiles': 1, 'single_tile': True,
                        'cost_raw': result.cost}
            result = game.paths.place_line(start, end, queue=bool(p.get('queue', False)))
        if result.failed:
            raise RuntimeError(f'Path line partially failed: {result.succeeded} success, {result.failed} failed')
        return {'success': True, 'tiles': result.succeeded, 'cost_raw': result.total_cost}

    if a == 'stall_build':
        from pyrct2._generated.enums import Direction
        obj = _resolve_object(p['object_path'])
        with _normal_gameplay(game):
            ride = game.rides.place_stall(
                obj, _tile(p['tile']), direction=Direction(int(p.get('direction', 0))))
            if p.get('auto_open', False):
                ride.open()  # Native open-ride action; may reject unavailable facilities.
        return {'success': True, 'ride_id': ride.data.id, 'built': True,
                'opened': bool(p.get('auto_open', False)),
                'access_verified': False}

    if a == 'flat_ride_build':
        from pyrct2._generated.enums import Direction
        # A fully planned ride requires distinct paths: queue to entrance,
        # public walking path to exit. Do not silently construct orphan rides.
        if not p.get('queue_tiles') or 'exit_path_tiles' not in p:
            raise ValueError('Connected flat-ride plan requires queue_tiles and exit_path_tiles')
        with _normal_gameplay(game):
            ride = game.rides.place_flat_ride(
                _resolve_object(p['object_path']), _tile(p['tile']),
                _tile(p['entrance']), _tile(p['exit']),
                direction=Direction(int(p.get('direction', 1))))
            for t in p['queue_tiles']:
                game.paths.place(_tile(t), queue=True)
            for t in p['exit_path_tiles']:
                game.paths.place(_tile(t), queue=False)
            if p.get('auto_open', False):
                ride.open()
        return {'success': True, 'ride_id': ride.data.id, 'built': True,
                'planned_queue_tiles': len(p['queue_tiles']),
                'planned_exit_path_tiles': len(p['exit_path_tiles']),
                'opened_requested': bool(p.get('auto_open', False)),
                'access_verified': False}

    if a == 'tracked_ride_station':
        # Incomplete coaster: station-only is a construction step, not an open ride.
        from pyrct2._generated.enums import Direction
        ride = game.rides.create_tracked_ride(
            _resolve_object(p['object_path']), _tile(p['station_origin']),
            station_length=_int(p.get('station_length', 3), 'station_length', 1),
            direction=Direction(int(p.get('direction', 0))))
        return {'success': True, 'ride_id': ride.data.id, 'station_only': True}

    if a == 'land_raise':
        # Native terrain elevation changes, requires verified rectangular bounds.
        for field in ('x', 'y', 'x1', 'y1', 'x2', 'y2'):
            _int(p[field], field)
        return _ok(game.execute('landraise', {
            **{field: p[field] for field in ('x', 'y', 'x1', 'y1', 'x2', 'y2')},
            'selectionType': int(p.get('selection_type', 0))
        }), a)

    if a == 'scenery_place':
        for field in ('x', 'y', 'z', 'object'):
            _int(p[field], field)
        return _ok(game.execute('smallsceneryplace', {
            'x': p['x'], 'y': p['y'], 'z': p['z'],
            'direction': int(p.get('direction', 0)),
            'quadrant': int(p.get('quadrant', 0)), 'object': p['object'],
            'primaryColour': 0, 'secondaryColour': 0
        }), a)

    if a == 'staff_patrol':
        return _ok(game.execute('staffsetpatrolarea', {
            'id': _int(p['staff_id'], 'staff_id'),
            'x1': _int(p['x1'], 'x1'), 'y1': _int(p['y1'], 'y1'),
            'x2': _int(p['x2'], 'x2'), 'y2': _int(p['y2'], 'y2'),
            'mode': 0,  # SET, verify against installed API before use.
        }), a)

    raise ValueError(f'No dispatcher for {spec.name} / {a}')
