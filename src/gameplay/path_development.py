"""Conservative native path editing; never change ownership, cash or outcomes.

Only flat owned clear sites and flat ground-level public paths are edited.
Protect gates, queues, stations and adjacent track/scenery. Native engine
queries and graph postconditions are authoritative. No speculative mutation retry.
"""
from dataclasses import replace
from .catalog import ActionSpec
from .construction import _NATIVE_DELTAS, gate_reachable_paths, query
from .controller import _normal_gameplay, _ok
from bridge.compact_rides import is_transport_error, NativeTransportError

PATH_KINDS={'path_expand','path_remove','path_reroute','path_amenity'}

def site_key(args):
    return tuple(args.get('tile',args.get('start',(args.get('path_tiles') or [[]])[0])))
def neighbors(p):
    return [(p[0]+x,p[1]+y) for x,y in _NATIVE_DELTAS]

def flat_public(cell):
    if not cell or not cell.surface or not cell.surface.get('hasOwnership') or cell.surface.get('slope')!=0:return None
    els=[e for e in cell.elements if e.get('type')!='surface' and not e.get('isGhost',False)]
    if len(els)!=1:return None
    r=els[0]
    if r.get('type')=='footpath' and r.get('isQueue') is False and r.get('slopeDirection') is None and r.get('baseZ')==cell.surface_z:return r
    return None

def protected(cell):
    return cell is None or any(not e.get('isGhost',False) and (e.get('type') not in ('surface','footpath') or e.get('isQueue',False)) for e in cell.elements)

def removal_candidate(cells,p):
    r=flat_public(cells.get(p))
    return bool(r and r.get('addition') is None and not any(protected(cells.get(n)) for n in neighbors(p)))

def plan_path_edits(game,survey):
    c=survey.cells; reach=survey.reachable_paths; out={k:[] for k in PATH_KINDS}
    def clear(p,z):return survey.is_clear(p) and c[p].surface_z==z
    for anchor in sorted(reach):
        row=flat_public(c.get(anchor))
        if not row:continue
        z=row['baseZ']
        if row.get('addition') is None and int(row.get('edges',0)).bit_count()<4:
            out['path_amenity'].append(dict(tile=list(anchor),z=z))
        if removal_candidate(c,anchor) and int(row.get('edges',0)).bit_count()==1:
            out['path_remove'].append(dict(tile=list(anchor),z=z))
        for dx,dy in _NATIVE_DELTAS:
            line=[(anchor[0]+i*dx,anchor[1]+i*dy) for i in (1,2,3)]
            if all(clear(p,z) for p in line):
                out['path_expand'].append(dict(path_anchor=list(anchor),path_tiles=[list(p) for p in line]))
        # Replace a 90-degree bend with the opposite corner of the square.
        if not removal_candidate(c,anchor) or int(row.get('edges',0)).bit_count()!=2:continue
        ns=[n for d,n in enumerate(neighbors(anchor)) if row['edges'] & (1<<d)]
        a,b=ns
        if a[0]==b[0] or a[1]==b[1]:continue
        target=(a[0]+b[0]-anchor[0],a[1]+b[1]-anchor[1])
        if a in reach and b in reach and clear(target,z):
            out['path_reroute'].append(dict(tile=list(anchor),z=z,path_anchor=list(a),path_tiles=[list(target)],other_anchor=list(b)))
    # Resolve only loaded native additions, never load objects into scenario.
    try:rows=query(game,'get_objects',{'type':'footpath_addition'})
    except Exception as exc:
        if is_transport_error(exc):raise
        rows=[]
    if not isinstance(rows,list):raise NativeTransportError('Invalid native footpath addition list')
    loaded={}
    for r in rows:
        name=str(r.get('identifier','')).lower()
        for k,prefix in [('bench','bench'),('bin','litter'),('lamp','lamp')]:
            if name.split('.')[-1].startswith(prefix) and type(r.get('index')) is int:loaded.setdefault(k,r['index'])
    return out,loaded

def execute_path_edit(game,spec):
    from .integrated import _strict_path_cell, extend_connected_path, DevelopmentIntegrityError
    args=spec.args; kind=spec.kind
    def cell(p):return _strict_path_cell(game,p)
    def remove_native(p,z):
        with _normal_gameplay(game):
            _ok(game.execute('footpathremove',{'x':p[0]*32,'y':p[1]*32,'z':z}),'remove public path')
    def safe_remove(p,z):
        cells={n:cell(n) for n in [p,*neighbors(p)]}
        if not removal_candidate(cells,p) or cells[p].surface_z!=z:raise ValueError('Path removal would risk protected access or geometry')
        prior,_=gate_reachable_paths(game)
        if p not in prior:raise ValueError('Removal target is not reachable')
        hypothetical,_=gate_reachable_paths(game,{k:v for k,v in prior.items() if k!=p})
        def keys(rows):return {(k,r['baseZ'],r.get('slopeDirection')) for k,rs in rows.items() for r in rs}
        required=keys({k:v for k,v in prior.items() if k!=p})
        if not required<=keys(hypothetical):raise ValueError('Removal would disconnect existing public paths')
        try:remove_native(p,z)
        except Exception as exc:
            if is_transport_error(exc):raise
            if not flat_public(cell(p)):raise DevelopmentIntegrityError('Native removal mutated despite error') from exc
            raise
        after,_=gate_reachable_paths(game)
        if any(e.get('type')=='footpath' and not e.get('isGhost',False) for e in cell(p).elements) or not required<=keys(after):raise DevelopmentIntegrityError('Native removal postcondition failed')
    if kind=='path_amenity':
        p=tuple(args['tile']); r=flat_public(cell(p)); reached,_=gate_reachable_paths(game)
        if not r or r.get('addition') is not None or p not in reached or r['baseZ']!=args['z']:raise ValueError('Amenity target changed')
        with _normal_gameplay(game):
            response=_ok(game.execute('footpathadditionplace',{'x':p[0]*32,'y':p[1]*32,'z':args['z'],'object':args['object_index']}),'place path amenity')
        after=flat_public(cell(p))
        if not after or after.get('addition') is None:raise DevelopmentIntegrityError('Native amenity accepted but not observed')
        return dict(success=True,amenity=args['amenity'],tile=list(p),cost_raw=response.get('cost'),postcondition_passed=True)
    if kind=='path_remove':
        safe_remove(tuple(args['tile']),args['z']);return dict(success=True,removed_tiles=[args['tile']],postcondition_passed=True)
    placed=[];anchor=tuple(args['path_anchor']); old_removed=False
    prior,_=gate_reachable_paths(game)
    prior_keys={(p,r['baseZ'],r.get('slopeDirection')) for p,rs in prior.items() for r in rs}
    costs=[]
    try:
        for t in args['path_tiles']:
            p=tuple(t); result=extend_connected_path(game,ActionSpec(spec.name,'path_line',dict(start=t,end=t,path_anchor=list(anchor),queue=False)))
            placed.append((p,cell(p).surface_z));anchor=p
            if isinstance(result.get('cost_raw'),(int,float)):costs.append(result['cost_raw'])
        if kind=='path_reroute':
            safe_remove(tuple(args['tile']),args['z']);old_removed=True
    except Exception as exc:
        if isinstance(exc,DevelopmentIntegrityError) or is_transport_error(exc):raise
        # Only undo newly placed tiles. Never restore cash directly.
        try:
            for p,z in reversed(placed):remove_native(p,z)
            if any(not cell(p).owned_flat_clear for p,z in placed):raise RuntimeError('New path remains')
            restored,_=gate_reachable_paths(game)
            restored_keys={(p,r['baseZ'],r.get('slopeDirection')) for p,rs in restored.items() for r in rs}
            if not prior_keys<=restored_keys:raise RuntimeError('Rollback disconnected the pre-existing network')
        except Exception as cleanup:raise DevelopmentIntegrityError(f'Path edit rollback failed: {cleanup}') from cleanup
        raise RuntimeError(f'Native path edit rejected; new tiles cleaned: {exc}') from exc
    return dict(success=True,path_tiles=[list(p) for p,z in placed],removed_tiles=[args['tile']] if old_removed else [],access_verified=True,postcondition_passed=True,native_placement_cost_raw=sum(costs) if len(costs)==len(placed) else None)
