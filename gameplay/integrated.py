"""Integrated development actions. All changes go through native game actions.

The action space is fixed; ranked target selectors bind to current attractions
(including newly built ones). Geometry is planned separately and never changes
ownership, research or collision rules. Composite build failures are cleaned up
using paid native demolition/path removal, not a cash or map reset.
"""
from dataclasses import replace
import os
from .catalog import ActionSpec
from .controller import _normal_gameplay, _ok, _resolve_object, _tile
from .construction import (_tile_elements, direction_to,
                           spatial_precondition, survey_park, plan_construction,
                           gate_reachable_paths, survey_diagnostics, MapCell, query,
                           is_cardinal_neighbour, _NATIVE_DELTAS)
from bridge.ride_index import read_ride, remember_ride_id, forget_ride_id
from bridge.compact_rides import RideReadError, NativeTransportError, is_transport_error

from .path_development import PATH_KINDS, plan_path_edits, site_key

BUILD_KINDS = {'flat_ride_build', 'stall_build'}
DEVELOPMENT_KINDS = BUILD_KINDS | {'ride_demolish', 'shop_demolish', 'path_line'} | PATH_KINDS


class DevelopmentIntegrityError(RuntimeError):
    """Cleanup failed. Continuing would misrepresent the park state."""


def resolve_targets(specs, snapshot):
    """Bind ranked slots, using stable IDs and actual current status/profit.

    Rank zero is the worst cumulative-profit candidate, rank one is the next.
    A missing candidate disables only that slot. The policy chooses the role,
    not arbitrary ride IDs; ranks can change as the park changes.
    """
    resolved = []
    for spec in specs:
        if not spec.enabled or 'target_class' not in spec.args:
            resolved.append(spec); continue
        args = dict(spec.args)
        category = args.pop('target_class')
        rank = int(args.pop('target_rank', 0))
        selector=args.pop('target_selector','rank')
        rows = [r for r in snapshot['rides'] if
                r.get('classification') == category or
                category == 'facility' and r.get('classification') == 'facility']
        kind = spec.kind
        if kind in ('ride_price_delta','shop_price_delta'):
            slot=int(args.get('item_slot',0)) if kind=='shop_price_delta' else 0
            def adjustable(r):
                prices=r.get('prices_raw',[r.get('price_raw')])
                return (r.get('status')=='open' and slot<len(prices) and type(prices[slot]) is int and prices[slot]>=0 and
                        max(0,min(args['max_price_raw'],prices[slot]+args['delta_raw']))!=prices[slot])
            rows=[r for r in rows if adjustable(r)]
        if kind in ('ride_status','shop_status','facility_status'):
            rows = [r for r in rows if r.get('status') != args['status'] and
                    (args['status'] != 'testing' or r.get('status') == 'closed')]
        if kind == 'ride_inspection':
            maintenance = (snapshot.get('finance') or {}).get('maintenance_rides',{})
            rows = [r for r in rows if maintenance.get(str(r['ride_id']),{}).get('inspection_interval') not in (None,args['interval'])]
        if kind == 'ride_refurbish':
            maintenance = (snapshot.get('finance') or {}).get('maintenance_rides',{})
            rows = [r for r in rows if r.get('status') == 'closed' and
                    (maintenance.get(str(r['ride_id']),{}).get('reliability') or 0) < args.get('max_reliability',65)]
        # Prefer closed assets for demolition; otherwise use least profitable.
        rows.sort(key=lambda r: ((r.get('status') == 'open') if kind.endswith('demolish') else False,
                                 r.get('total_profit_raw') if isinstance(r.get('total_profit_raw'),(int,float)) else 0,
                                 r['ride_id']))
        if selector=='rotation' and rows:
            rank=int(snapshot.get('_decision_index',0))%len(rows)
        if rank >= len(rows):
            resolved.append(replace(spec, args=args, enabled=False)); continue
        args['ride_id'] = rows[rank]['ride_id']
        resolved.append(replace(spec,args=args))
    return resolved


def _invented_object(game, path, research, kind):
    obj = _resolve_object(path)
    if kind == 'flat_ride_build' and (obj.tiles_x,obj.tiles_y) != (3,3):
        return False
    if kind == 'stall_build' and (obj.tiles_x,obj.tiles_y) != (1,1):
        return False
    index = game.objects._require_loaded_index(obj)
    return any(r.get('type')=='ride' and r.get('object')==index
               for r in research.get('inventedItems',[]))


def plan_sites(game, specs, snapshot, *, blocked=frozenset(), flat_cache=None):
    """Survey regardless of current cash so future cash/loan changes unmask builds.

    Test real path reachability for every candidate's public-network anchor.
    Use several sites to allow recovery from native construction rejections.
    """
    warnings = {}
    try:
        survey = survey_park(game, radius=12, tile_batch=int(os.environ.get("OPENRCT2_RL_TILE_BATCH","8")), connected_network=True)
        check = lambda p: p in survey.reachable_paths
        plans = plan_construction(survey,cash_raw=10**9, max_per_kind=8,
                                  anchor_reachable=check,max_native_anchor_checks=max(32,len(survey.reachable_paths)),flat_cache=flat_cache)
        warnings['site_diagnostics']=survey_diagnostics(survey)
        warnings['site_diagnostics']['plans_by_kind']={k:sum(p['kind']==k for p in plans) for k in ('flat_ride_build','stall_build','path_line')}
        by_kind = {}
        for plan in plans:
            p = dict(plan['args']); kind=plan['kind']
            if kind in ('stall_build','path_line'):
                # Existing planner now records the exact public anchor.
                if not check(tuple(p['path_anchor'])): continue
            by_kind.setdefault(kind,[]).append(p)
        additions={}
        if any(s.kind in PATH_KINDS for s in specs):
            edits, additions=plan_path_edits(game,survey)
            by_kind.update(edits)
            warnings['path_edit_candidates']={k:len(v) for k,v in edits.items()}
            warnings['loaded_amenities']=additions
        if os.environ.get('OPENRCT2_RL_GUEST_TARGETING')=='1':
            hotspots=(snapshot.get('guest_happiness') or {}).get('diagnostics',{}).get('hotspots',[])
            if hotspots:
                def distance(plan):
                    pt=plan.get('tile',plan.get('path_anchor',plan.get('start')))
                    if not pt: return 10**9
                    return min((abs(pt[0]-h['tile'][0])+abs(pt[1]-h['tile'][1]))/max(1,h['count'])**0.5 for h in hotspots)
                for k in ('path_amenity','path_expand','path_line','stall_build'):
                    by_kind.get(k,[]).sort(key=distance)
    except Exception as exc:
        if is_transport_error(exc): raise NativeTransportError(f'Native map survey transport failed: {exc}') from exc
        warnings['survey']=f'{type(exc).__name__}: {exc}'
        by_kind={}; additions={}
    result=[]
    research=snapshot.get('research') or {}
    object_eligibility={}
    for spec in specs:
        if not spec.enabled or not spec.args.get('dynamic_site'):
            result.append(spec); continue
        args=dict(spec.args); args.pop('dynamic_site',None)
        slot=int(args.pop('site_slot',0))
        options=by_kind.get(spec.kind,[])
        # Each action can choose a different site. Never retry an already rejected
        # site/object in the same episode, unless map changes clear the blacklist.
        options=[p for p in options if (spec.name, site_key(p)) not in blocked]
        if slot>=len(options):
            result.append(replace(spec,args=args,enabled=False)); warnings[spec.name]='No connected clear site'; continue
        if spec.kind in BUILD_KINDS:
            try:
                key=(args['object_path'],spec.kind)
                if key not in object_eligibility:object_eligibility[key]=_invented_object(game,key[0],research,key[1])
                eligible=object_eligibility[key]
            except Exception as exc:
                if is_transport_error(exc): raise NativeTransportError(f'Object lookup transport failed: {exc}') from exc
                eligible=False; warnings[spec.name]=str(exc)
            if not eligible:
                result.append(replace(spec,args=args,enabled=False)); warnings.setdefault(spec.name,'Object not loaded and researched, or unsupported footprint'); continue
        plan=dict(options[slot]); plan.update(args); plan['auto_open']=True
        if spec.kind=='path_amenity':
            if args['amenity'] not in additions:
                result.append(replace(spec,args=args,enabled=False)); warnings[spec.name]='Amenity not loaded'; continue
            plan['object_index']=additions[args['amenity']]
        result.append(replace(spec,args=plan))
    return result,warnings


def _path_element(game, tile, queue, z):
    return next((e for e in _tile_elements(game,list(tile)) if e.get('type')=='footpath'
                 and not e.get('isGhost',False) and bool(e.get('isQueue',False))==queue
                 and e.get('baseZ')==z),None)


def _edge(a,b):
    # Native footpath edge bit order W,S,E,N as used in pyrct2.
    from pyrct2._generated.enums import EdgeBit
    delta=(b[0]-a[0],b[1]-a[1])
    return int({(-1,0):EdgeBit.WEST,(0,1):EdgeBit.SOUTH,(1,0):EdgeBit.EAST,(0,-1):EdgeBit.NORTH}[delta])


def verify_connected_build(game, kind, args, rid):
    """Validate native attraction, actual entrance/exit tiles and route edges.

    Does not rely on the old typed Ride model or unfiltered rides query.
    This proves connected geometry and accepted opening, not guest usage.
    """
    ride=read_ride(game,rid)
    if ride is None or ride.get('status')!='open':
        raise ValueError('Native ride/stall is absent or not open')
    reachable,_=gate_reachable_paths(game)
    check=lambda p,z: any(r.get('baseZ')==z and r.get('slopeDirection') is None for r in reachable.get(tuple(p),[]))
    z=next(e['baseZ'] for e in _tile_elements(game,args['tile']) if e.get('type')=='surface')
    if kind=='stall_build':
        anchor=args['path_anchor']
        if direction_to(tuple(args['tile']),tuple(anchor)) != args['direction']:
            raise ValueError('Stall is not facing planned public path')
        track=next((e for e in _tile_elements(game,args['tile']) if e.get('type')=='track' and e.get('ride')==rid),None)
        if track is None or track.get('direction') != args['direction']:
            raise ValueError('Stall track facing not confirmed')
        if not _path_element(game,anchor,False,z) or not check(tuple(anchor),z):
            raise ValueError('Stall public path not reachable at matching height')
        return
    stations=ride.get('stations') or []
    if not stations: raise ValueError('Native station data missing')
    for key in ('entrance','exit'):
        loc=stations[0].get(key)
        if not loc or (loc['x']//32,loc['y']//32)!=tuple(args[key]):
            raise ValueError(f'Native station {key} differs from plan')
    for station, route, anchor, queue in (
        (args['entrance'], args['queue_tiles'], args['queue_anchor'], True),
        (args['exit'], args['exit_path_tiles'], args['exit_anchor'], False)):
        element=next((e for e in _tile_elements(game,station) if e.get('type')=='entrance' and
                      e.get('ride')==rid and e.get('baseZ')==z),None)
        if element is None:
            raise ValueError(f'Native entrance/exit missing at {station}')
        if not _path_element(game,anchor,False,z) or not check(tuple(anchor),z):
            raise ValueError('Public anchor not reachable at ride height')
        sequence=[station,*route,anchor]
        # Native entrance direction faces the ride, so the access path is
        # one tile in the reverse native direction.
        d=element.get('direction')
        from .construction import _NATIVE_DELTAS
        if type(d) is not int or d not in range(4): raise ValueError('Missing native station direction')
        dx,dy=_NATIVE_DELTAS[(d+2)%4]
        if tuple(sequence[1])!=(station[0]+dx,station[1]+dy):
            raise ValueError('Native station faces away from planned route')
        for i,tile in enumerate(route,1):
            p=_path_element(game,tile,queue,z)
            if p is None:
                raise ValueError(f'Connected path missing at {tile}')
            # Native queue entrance edge should face station. Exit paths need
            # not have an edge to the exit itself (native exit disembark).
            required=_edge(tile,sequence[i+1])
            if queue or i>1: required |= _edge(tile,sequence[i-1])
            if queue and i==1 and p.get('ride') not in (None,rid):
                raise ValueError(f"Queue belongs to a different ride: {p.get('ride')}")
            if int(p.get('edges',0)) & required != required:
                raise ValueError(f'Path edges do not follow planned route at {tile}: {p}')
        if route and not (_path_element(game,anchor,False,z)['edges'] & _edge(anchor,route[-1])):
            raise ValueError('Public path lacks a reciprocal route edge')
        # All route edges and matching heights were checked above; the native
        # public graph proves the anchor leads to a real gate. No second legacy
        # BFS (which reverses N/S slope directions) is needed.


def _strict_path_cell(game, point):
    raw=query(game,'get_tile',{'x':point[0],'y':point[1]})
    if not isinstance(raw,dict) or not isinstance(raw.get('elements'),list):
        raise NativeTransportError(f'Cannot inspect path tile {point}: malformed native record')
    elements=raw['elements']
    if any(not isinstance(e,dict) for e in elements):
        raise NativeTransportError(f'Cannot inspect path tile {point}: malformed element')
    cell=MapCell(*point,tuple(elements))
    if cell.surface is None or type(cell.surface_z) is not int:
        raise NativeTransportError(f'Cannot inspect path tile {point}: missing surface or height')
    return cell


def extend_connected_path(game,spec):
    """One native public path tile. Validate using the same graph as ride builds.

    Never remove pre-existing infrastructure. A rejected placement is recoverable
    only when the formerly clear target is confirmed clear again. Real removal
    costs/refunds remain in the game ledger; no state or cash rewriting.
    """
    args=spec.args
    target=tuple(args['start']); anchor=tuple(args['path_anchor'])
    if target!=tuple(args['end']) or args.get('queue',False) or not is_cardinal_neighbour(target,anchor):
        raise ValueError('Expected one adjacent public path extension')
    before=_strict_path_cell(game,target)
    if not before.owned_flat_clear:
        raise ValueError('Path site no longer owned, flat and clear')
    z=before.surface_z
    reachable,_=gate_reachable_paths(game)
    if not any(r.get('baseZ')==z and r.get('slopeDirection') is None for r in reachable.get(anchor,[])):
        raise ValueError('Planned public anchor no longer reachable at target height')
    with _normal_gameplay(game):
        try:
            result=game.paths.place(_tile(list(target)),queue=False)
            cell=_strict_path_cell(game,target)
            paths=[r for r in cell.elements if r.get('type')=='footpath' and not r.get('isGhost',False)]
            if len(paths)!=1 or paths[0].get('baseZ')!=z or paths[0].get('isQueue') is not False or paths[0].get('slopeDirection') is not None:
                raise ValueError(f'Native public path missing or unexpected geometry at {target}')
            reached,_=gate_reachable_paths(game)
            d=_NATIVE_DELTAS.index((anchor[0]-target[0],anchor[1]-target[1]))
            if not any(r.get('baseZ')==z and r.get('slopeDirection') is None and r['edges'] & (1<<d) for r in reached.get(target,[])):
                raise ValueError(f'New public path not connected to planned anchor: {target} -> {anchor}')
            if not any(r.get('baseZ')==z and r.get('slopeDirection') is None and r['edges'] & (1<<((d+2)%4)) for r in reached.get(anchor,[])):
                raise ValueError(f'Anchor lacks reciprocal edge: {anchor} -> {target}')
        except Exception as exc:
            try:
                cell=_strict_path_cell(game,target)
                paths=[r for r in cell.elements if r.get('type')=='footpath' and not r.get('isGhost',False)]
                for r in paths:
                    if type(r.get('baseZ')) is not int:
                        raise RuntimeError('Cannot determine native removal height')
                    _ok(game.execute('footpathremove',{'x':target[0]*32,'y':target[1]*32,'z':r['baseZ']}),'cleanup new path')
                if not _strict_path_cell(game,target).owned_flat_clear:
                    raise RuntimeError('Formerly clear target not restored')
            except Exception as cleanup:
                raise DevelopmentIntegrityError(f'Path extension failed at {target} ({exc}); native cleanup failed ({cleanup})') from cleanup
            if is_transport_error(exc):
                raise NativeTransportError(f'Path extension transport failed at {target}: {exc}') from exc
            raise RuntimeError(f'Path extension rejected at {target}; native cleanup verified: {exc}') from exc
    return {'success':True,'tiles':1,'single_tile':True,'path_tiles':[list(target)],
            'path_anchor':list(anchor),'access_verified':True,'postcondition_passed':True,
            'cost_raw':getattr(result,'cost',None)}


def build_connected(game,spec):
    """Create native stock flat ride/stall, connect and open, with cleanup.

    Reuses pyrct2's object resolver, track type and orientation helpers, but
    records the native ride ID immediately so partial builds can be removed.
    """
    from pyrct2.park._rides import _resolve_ride_type,_resolve_track_type,_entrance_direction
    from pyrct2._generated.enums import Direction
    from pyrct2.world import Tile
    args=spec.args; kind=spec.kind
    if not spatial_precondition(game,kind,args):
        raise ValueError('Site no longer legal')
    obj=_resolve_object(args['object_path']); tile=_tile(args['tile']); direction=Direction(args['direction'])
    objindex=game.objects._require_loaded_index(obj)
    research=_ok(game.execute('park'),'park')['payload'].get('research',{})
    if not _invented_object(game,args['object_path'],research,kind):
        raise ValueError('Object is not researched and loaded')
    cash0=_ok(game.execute('park.cash'),'park.cash')['payload']
    rid=None; placed=[]
    with _normal_gameplay(game):
        try:
            result=_ok(game.execute('ridecreate',{'rideType':int(_resolve_ride_type(obj)),
                       'rideObject':objindex,'entranceObject':0,'colour1':0,'colour2':0,'inspectionInterval':2}),'ridecreate')
            rid=int(result['payload']['ride']); remember_ride_id(game,rid)
            z=game.world.resolve_height(tile,None)
            _ok(game.execute('trackplace',{'x':tile.x*32,'y':tile.y*32,'z':z,
                'direction':int(direction),'ride':rid,'trackType':int(_resolve_track_type(obj)),
                'rideType':int(_resolve_ride_type(obj)),'brakeSpeed':0,'colour':0,'seatRotation':4,
                'trackPlaceFlags':0,'isFromTrackDesign':False}),'trackplace')
            if kind=='flat_ride_build':
                footprint=set(game.rides.get_footprint(obj,tile,direction))
                for key,is_exit in [('entrance',False),('exit',True)]:
                    t=_tile(args[key])
                    _ok(game.execute('rideentranceexitplace',{'x':t.x*32,'y':t.y*32,
                         'direction':int(_entrance_direction(t,footprint,direction)),
                         'ride':rid,'station':0,'isExit':is_exit}),key)
                # Connect exit from public anchor inward; queue from station
                # outward so the native queue chain associates with the ride.
                for route,queue in [(list(reversed(args['exit_path_tiles'])),False),(args['queue_tiles'],True)]:
                    for p in route:
                        game.paths.place(_tile(p),queue=queue); placed.append(p)
            _ok(game.execute('ridesetstatus',{'ride':rid,'status':1}),'open new attraction')
            verify_connected_build(game,kind,args,rid)
        except Exception as exc:
            try:
                if rid is not None and read_ride(game,rid) is not None:
                    _ok(game.execute('ridedemolish',{'ride':rid,'modifyType':0}),'cleanup ride')
                    if read_ride(game,rid) is not None: raise RuntimeError('Ride remains')
                    forget_ride_id(game,rid)
                for p in reversed(placed):
                    if any(e.get('type')=='footpath' and not e.get('isGhost') for e in _tile_elements(game,p)):
                        game.paths.remove(_tile(p))
                    if any(e.get('type')=='footpath' and not e.get('isGhost') for e in _tile_elements(game,p)):
                        raise RuntimeError(f'Path remains at {p}')
            except Exception as cleanup:
                raise DevelopmentIntegrityError(f'Build failed ({exc}); native cleanup failed ({cleanup})') from cleanup
            if is_transport_error(exc): raise NativeTransportError(f'Native construction transport failed: {exc}') from exc
            raise RuntimeError(f'Connected build rejected; native cleanup performed: {exc}') from exc
    return {'success':True,'ride_id':rid,'built':True,'access_verified':True,
            'postcondition_passed':True,'object_path':args['object_path'],
            'tile':args['tile'],'path_tiles':placed,'cash_change_during_action_raw':
                _ok(game.execute('park.cash'),'park.cash')['payload']-cash0}


def demolish(game,spec):
    rid=spec.args['ride_id']; row=read_ride(game,rid)
    classification='ride' if spec.kind=='ride_demolish' else spec.args.get('classification','stall')
    if row is None or row.get('classification')!=classification:
        raise ValueError('Demolition target no longer matches')
    before=_ok(game.execute('park.cash'),'park.cash')['payload']
    with _normal_gameplay(game):
        if row['status']!='closed':
            _ok(game.execute('ridesetstatus',{'ride':rid,'status':0}),'close for demolition')
        response=_ok(game.execute('ridedemolish',{'ride':rid,'modifyType':0}),'demolish')
        if read_ride(game,rid) is not None:
            raise DevelopmentIntegrityError(f'Native demolition accepted but ride {rid} remains')
        forget_ride_id(game,rid)
    return {'success':True,'demolished':True,'ride_id':rid,'name':row.get('name'),
            'classification':classification,'native_cost_raw':response.get('cost'),
            'cash_change_during_action_raw':_ok(game.execute('park.cash'),'park.cash')['payload']-before}
