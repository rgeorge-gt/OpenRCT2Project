"""Map-informed construction candidates based on pyrct2's existing map endpoints.

No cheats, no map writes, and no placement in discovery mode.  Candidate
positions are *plausible*, not engine-certified.  OpenRCT2 game actions make
final decisions in a disposable process during validation.

"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable
from functools import cached_property
from copy import deepcopy

from .catalog import ActionSpec

class MapQueryUnavailable(RuntimeError):
    """The installed bridge does not expose required native read endpoints."""


def query(game, endpoint: str, args: dict | None = None):
    response = game.execute(endpoint, args) if args is not None else game.execute(endpoint)
    if not isinstance(response, dict) or not response.get('success'):
        raise MapQueryUnavailable(f'{endpoint} unsupported or failed: {response}')
    return response.get('payload')


def is_cardinal_neighbour(a: tuple[int,int], b: tuple[int,int]) -> bool:
    return abs(a[0]-b[0]) + abs(a[1]-b[1]) == 1


def neighbours(point: tuple[int,int]):
    x,y = point
    return ((x,y-1), (x+1,y), (x,y+1), (x-1,y))


def direction_to(src: tuple[int,int], dst: tuple[int,int]) -> int:
    """Native stall-facing direction (matches pyrct2's _stall_path_info).

    The generated enums map WEST=0, NORTH=1, EAST=2, SOUTH=3, while
    the underlying ride track reverses north/south for visual stall facing.
    The values below are INTERNAL direction arguments for place_stall().
    """
    delta = (dst[0]-src[0],dst[1]-src[1])
    values={(0,-1):3,(1,0):2,(0,1):1,(-1,0):0}
    if delta not in values:
        raise ValueError('Direction target must be on a neighboring tile')
    return values[delta]


@dataclass(frozen=True)
class MapCell:
    x: int
    y: int
    elements: tuple[dict,...]

    @cached_property
    def surface(self) -> dict | None:
        return next((e for e in self.elements if e.get('type') == 'surface'),None)

    @cached_property
    def owned_flat_clear(self) -> bool:
        surface = self.surface
        if not surface:
            return False
        # Fail closed: missing ownership is not evidence of land rights.
        if surface.get('hasOwnership') is not True:
            return False
        if surface.get('slope') != 0 or surface.get('waterHeight',0) != 0:
            return False
        return not any(e.get('type')!='surface' and not e.get('isGhost',False)
                       for e in self.elements)

    @cached_property
    def surface_z(self) -> int | None:
        return self.surface.get('baseZ') if self.surface else None


@dataclass
class Survey:
    bounds: tuple[int,int]
    area: tuple[int,int,int,int]
    cells: dict[tuple[int,int], MapCell]
    paths: dict[tuple[int,int],list[dict]]
    reachable_paths: frozenset[tuple[int,int]]
    diagnostics: dict = field(default_factory=dict)

    @cached_property
    def clear_points(self):
        return frozenset(p for p,c in self.cells.items() if c.owned_flat_clear)

    @cached_property
    def flat_path_heights(self):
        return {p:frozenset(e.get("baseZ") for e in self.paths.get(p,[]) if not e.get("isQueue",False) and e.get("slopeDirection") is None) for p in self.reachable_paths}

    @cached_property
    def geometry_rows(self):
        # Exact row bitmaps, grouped by native Z. No probabilistic hashes.
        clear=defaultdict(lambda:defaultdict(int)); paths=defaultdict(lambda:defaultdict(int))
        for x,y in self.clear_points:
            clear[self.cells[x,y].surface_z][y] |= 1<<x
        for (x,y),heights in self.flat_path_heights.items():
            for z in heights:paths[z][y] |= 1<<x
        return clear,paths

    def is_clear(self, p):
        return p in self.clear_points

    def is_path(self, p):
        return p in self.reachable_paths

    def cleared_rect(self, x, y, width, height):
        points=[(i,j) for i in range(x,x+width) for j in range(y,y+height)]
        if not all(self.is_clear(p) for p in points):
            return False
        return len({self.cells[p].surface_z for p in points}) == 1


def _largest_path_component(path_points: set[tuple[int,int]]):
    remaining=set(path_points)
    largest=set()
    while remaining:
        initial=remaining.pop()
        component={initial}
        queue=deque([initial])
        while queue:
            for n in neighbours(queue.popleft()):
                if n in remaining:
                    remaining.remove(n)
                    component.add(n)
                    queue.append(n)
        if len(component)>len(largest):
            largest=component
    return largest


# Native OpenRCT2 v0.5.6 Map.cpp TileDirectionDelta, NOT pyrct2 DIR_DELTA.
# The installed client reverses north/south in its ParkEntrance arrival helper.
_NATIVE_DELTAS = ((-1,0),(0,1),(1,0),(0,-1))


def _read_path_map(game):
    rows=query(game,'get_elements_by_type',{'type':'footpath'})
    if not isinstance(rows,list):
        raise MapQueryUnavailable('Footpath response is not a list')
    paths=defaultdict(list)
    for e in rows:
        if not isinstance(e,dict) or not all(k in e for k in ('tileX','tileY')):
            raise MapQueryUnavailable('Footpath response omitted tile coordinates')
        if not e.get('isGhost',False):
            paths[(int(e['tileX']),int(e['tileY']))].append(e)
    return dict(paths)


def _edge_height(row, d):
    if type(row.get('edges')) is not int or type(row.get('baseZ')) is not int:
        raise MapQueryUnavailable('Footpath missing native height or edge bitmask')
    if not row['edges'] & (1<<d): return None
    slope=row.get('slopeDirection')
    if slope is None: return row['baseZ']
    if type(slope) is not int or slope not in range(4):
        raise MapQueryUnavailable('Invalid native footpath slope direction')
    if d==slope: return row['baseZ']+16
    if d==(slope+2)%4: return row['baseZ']
    return None


def gate_reachable_paths(game, paths=None):
    """Public path graph from native entrance elements, reciprocal edges and Z.

    Only an owned, connected path beside a real centre gate can seed the graph.
    Inspect both gate-axis sides rather than trusting the old client's inferred
    arrival tile. No land rights or path edges are changed.
    """
    paths=_read_path_map(game) if paths is None else paths
    public={p:[r for r in rows if r.get('isQueue') is False] for p,rows in paths.items()}
    public={p:rows for p,rows in public.items() if rows}
    entrances=query(game,'get_elements_by_type',{'type':'entrance'})
    if not isinstance(entrances,list): raise MapQueryUnavailable('Invalid entrance response')
    gates=[e for e in entrances if e.get('object')==2 and e.get('sequence')==0 and not e.get('isGhost',False)]
    evidence=[]; seeds=set()
    for gate in gates:
        gx,gy,z,d=(gate.get(k) for k in ('tileX','tileY','baseZ','direction'))
        if not all(type(v) is int for v in (gx,gy,z,d)) or d not in range(4):
            raise MapQueryUnavailable(f'Invalid native park gate: {gate}')
        for side in (d,(d+2)%4):
            dx,dy=_NATIVE_DELTAS[side]; p=(gx+dx,gy+dy)
            els=_tile_elements(game,list(p)); surf=next((e for e in els if e.get('type')=='surface'),{})
            # The outside approach path is usually unowned. Do not seed it.
            owned=surf.get('hasOwnership') is True
            rows=public.get(p,[])
            matches=[i for i,r in enumerate(rows) if _edge_height(r,(side+2)%4)==z]
            evidence.append({'gate':[gx,gy,z,d],'arrival':list(p),'owned':owned,
                             'ownership':surf.get('ownership'),'path_count':len(rows),'matching_edges':len(matches)})
            if owned: seeds.update((p,i) for i in matches)
    seen=set(seeds); queue=deque(sorted(seeds))
    while queue:
        p,i=queue.popleft(); row=public[p][i]
        for d,(dx,dy) in enumerate(_NATIVE_DELTAS):
            z=_edge_height(row,d)
            if z is None: continue
            target=(p[0]+dx,p[1]+dy)
            for j,other in enumerate(public.get(target,[])):
                node=(target,j)
                if node not in seen and _edge_height(other,(d+2)%4)==z:
                    seen.add(node);queue.append(node)
    reached=defaultdict(list)
    for p,i in sorted(seen): reached[p].append(public[p][i])
    info={'gate_count':len(gates),'gate_sides':evidence,'seed_paths':len(seeds),
          'entrance_record_sample':[{k:e.get(k) for k in ('tileX','tileY','baseZ','direction','object','sequence')} for e in entrances[:20]],
          'public_path_tiles':len(public),'reachable_path_tiles':len(reached)}
    return dict(reached),info


def survey_diagnostics(survey):
    counts=Counter({k:0 for k in ('surveyed_tiles','missing_surface','unowned_or_missing_ownership','owned','sloped','water','occupied','owned_flat_clear')})
    for cell in survey.cells.values():
        counts['surveyed_tiles']+=1
        surface=cell.surface
        if not surface: counts['missing_surface']+=1; continue
        if surface.get('hasOwnership') is not True:
            counts['unowned_or_missing_ownership']+=1;continue
        counts['owned']+=1
        if surface.get('slope') != 0: counts['sloped']+=1;continue
        if surface.get('waterHeight',0)!=0: counts['water']+=1;continue
        if not cell.owned_flat_clear: counts['occupied']+=1;continue
        counts['owned_flat_clear']+=1
    # Count geometry independently of action availability and research.
    x1,y1,x2,y2=survey.area
    counts['clear_3x3_footprints']=sum(survey.cleared_rect(x,y,3,3)
                                      for y in range(y1,y2-1) for x in range(x1,x2-1))
    counts['clear_path_neighbours']=sum(any(survey.is_clear(n) for n in neighbours(p))
                                         for p in survey.reachable_paths)
    counts['same_height_path_neighbours']=sum(any(survey.is_clear(n) and _matches_normal_path_height(survey,p,survey.cells[n].surface_z)
                                                 for n in neighbours(p)) for p in survey.reachable_paths)
    return {**survey.diagnostics,**counts,'area':list(survey.area),'map_size':list(survey.bounds),
            'surface_sample':[{'tile':[c.x,c.y],**{k:c.surface.get(k) for k in ('hasOwnership','ownership','baseZ','slope','waterHeight')}}
                              for c in list(survey.cells.values())[:8] if c.surface]}


def survey_park(game, *, center: tuple[int,int] | None=None, radius=14, tile_batch=None, connected_network=False) -> Survey:
    """Fetch one bounded neighborhood by TCP; never mutate park state.

    If center omitted, survey near the median tile in the largest physically
    adjacent *non-queue* footpath cluster. This is a heuristic, not a route
    or terrain guarantee.
    """
    if type(radius) is not int or not (4 <= radius <= 30):
        raise ValueError('radius must be an integer between 4 and 30')
    dims=query(game,'get_map_size')
    if not isinstance(dims,dict) or not all(k in dims for k in ('x','y')):
        raise MapQueryUnavailable(f'Unexpected get_map_size shape: {dims!r}')
    maxx,maxy=int(dims['x']),int(dims['y'])
    path_map=_read_path_map(game)
    diagnostics={}
    normal={p for p,els in path_map.items() if any(not e.get('isQueue',False) for e in els)}
    if connected_network:
        path_map,diagnostics=gate_reachable_paths(game,path_map)
        main=set(path_map)
        # Keep the diagnostics even if no seed was found. Survey around the
        # physical public paths so the report distinguishes land vs connectivity.
        if not main and not normal: raise MapQueryUnavailable('No public paths found')
    else:
        main=_largest_path_component(normal)
        if not main: raise MapQueryUnavailable('No normal path network visible on the map')
    center_points=main or normal
    if center is None:
        # Median tiling avoids anchoring to a random isolated path end.
        xx=sorted(x for x,_ in center_points)
        yy=sorted(y for _,y in center_points)
        center=(xx[len(xx)//2], yy[len(yy)//2])
    else:
        if len(center)!=2 or not all(type(x) is int for x in center):
            raise ValueError('center must be a pair of integer tile coordinates')
    x1,y1=max(1,center[0]-radius),max(1,center[1]-radius)
    x2,y2=min(maxx-2,center[0]+radius),min(maxy-2,center[1]+radius)
    if connected_network:
        # Survey the full guest-accessible network plus a construction margin,
        # instead of a median-centred square that can omit park outskirts.
        # Bound the survey to the path network, never assume unobserved tiles.
        x1=max(1,min(x for x,y in center_points)-radius)
        y1=max(1,min(y for x,y in center_points)-radius)
        x2=min(maxx-2,max(x for x,y in center_points)+radius)
        y2=min(maxy-2,max(y for x,y in center_points)+radius)
    if tile_batch is not None and (type(tile_batch) is not int or not 1<=tile_batch<=16):
        raise ValueError('tile_batch must be an integer from 1 to 16')
    # Keep the integrated bridge's NDJSON responses bounded. A 49x49 map
    # response can exceed a megabyte. Do not discard any requested tiles.
    batch=tile_batch or max(x2-x1+1,y2-y1+1)
    raw_tiles=[]
    for bx in range(x1,x2+1,batch):
        for by in range(y1,y2+1,batch):
            rows=query(game,'get_tiles',{'x1':bx,'y1':by,
                'x2':min(x2,bx+batch-1),'y2':min(y2,by+batch-1)})
            if not isinstance(rows,list):
                raise MapQueryUnavailable('get_tiles response was not a list')
            raw_tiles.extend(rows)
    cells={}
    for tile in raw_tiles:
        if isinstance(tile,dict) and isinstance(tile.get('elements'),list):
            p=(tile.get('x'),tile.get('y'))
            if all(type(v) is int for v in p):
                cells[p]=MapCell(p[0],p[1],tuple(tile['elements']))
    if not cells:
        raise MapQueryUnavailable('get_tiles returned no usable map cells')
    if tile_batch is not None and len(cells)!=(x2-x1+1)*(y2-y1+1):
        raise MapQueryUnavailable('Batched native map survey did not cover every requested tile')
    return Survey((maxx,maxy),(x1,y1,x2,y2),cells,dict(path_map),frozenset(main),diagnostics)


def _matches_normal_path_height(survey: Survey, p: tuple[int, int], z: int) -> bool:
    return z in survey.flat_path_heights.get(p, ())


def route_to_main_path(
    survey: Survey,
    first: tuple[int, int],
    z: int,
    *,
    forbidden: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
    max_new_tiles: int = 6,
    require_new_path: bool = False,
) -> dict | None:
    """Find a flat, legal, cardinal route to an existing main-network path.

    `first` must be the tile immediately OUTSIDE a station entrance/exit,
    not the station tile itself. Ordinary OpenRCT2 actions will still decide
    whether a proposed route is buildable.

    Returns {tiles: [[x,y], ...], anchor: [x,y]} where tiles are NEW paths
    to place and anchor is an EXISTING non-queue path. A zero-tile route
    (exit directly adjacent to an existing path) is allowed for exits only.
    """
    if first in forbidden:
        return None
    if _matches_normal_path_height(survey, first, z):
        if require_new_path:
            return None  # Never overwrite a public path with a queue.
        return {'tiles': [], 'anchor': list(first)}
    if not survey.is_clear(first) or survey.cells[first].surface_z != z:
        return None
    queue = deque([(first,)])
    seen = {first}
    while queue:
        route = queue.popleft()
        tile = route[-1]
        for nxt in neighbours(tile):
            if nxt in forbidden:
                continue
            if _matches_normal_path_height(survey, nxt, z):
                return {'tiles': [list(t) for t in route], 'anchor': list(nxt)}
        if len(route) >= max_new_tiles:
            continue
        for nxt in neighbours(tile):
            if nxt in seen or nxt in forbidden:
                continue
            if not survey.is_clear(nxt):
                continue
            if survey.cells[nxt].surface_z != z:
                continue
            seen.add(nxt)
            queue.append(route + (nxt,))
    return None


def _perimeter_access_options(x: int, y: int):
    """(access tile, first outward path tile) around a 3x3 footprint."""
    for k in range(3):
        yield (x+k, y-1), (x+k, y-2)
        yield (x+k, y+3), (x+k, y+4)
        yield (x-1, y+k), (x-2, y+k)
        yield (x+3, y+k), (x+4, y+k)


def _flat_candidate(survey: Survey, x: int, y: int, *, max_new_tiles: int = 12) -> dict | None:
    """Plan a 3x3 ride plus guest paths, choosing short distinct routes.

    Unlike the previous placeholder, `tile` is explicitly the CENTER of the
    3x3 footprint, per pyrct2's place_flat_ride() implementation.
    """
    if not survey.cleared_rect(x, y, 3, 3):
        return None
    footprint = {(i,j) for i in range(x,x+3) for j in range(y,y+3)}
    z = survey.cells[x, y].surface_z
    access_options = []
    for access, outward in _perimeter_access_options(x, y):
        if access in footprint or not survey.is_clear(access):
            continue
        if survey.cells[access].surface_z != z:
            continue
        access_options.append((access, outward))
    choices = []
    best_score = float("inf")
    for entrance, entrance_out in access_options:
        entry_route = route_to_main_path(
            survey, entrance_out, z,
            forbidden=footprint | {entrance},
            max_new_tiles=max_new_tiles, require_new_path=True,
        )
        if entry_route is None:
            continue
        if len(entry_route['tiles']) > best_score:
            continue
        used = {tuple(p) for p in entry_route['tiles']}
        for exit_pos, exit_out in access_options:
            if entrance == exit_pos or exit_pos in used:
                continue
            # Prevent the route from crossing either access building or the queue.
            forbidden = footprint | {entrance,exit_pos} | used
            exit_route = route_to_main_path(
                survey, exit_out, z, forbidden=forbidden,
                max_new_tiles=max_new_tiles, require_new_path=False,
            )
            if exit_route is None:
                continue
            score = len(entry_route['tiles']) + len(exit_route['tiles'])
            if score <= best_score:
                best_score = score
                choices.append((score, entrance, exit_pos, entry_route, exit_route))
    if not choices:
        return None
    score, entrance, exit_pos, entry_route, exit_route = min(
        choices, key=lambda item: (item[0], item[1], item[2])
    )
    return {
        'object_path': 'RideObjects.gentle.MERRY_GO_ROUND',
        'tile': [x+1, y+1],  # center of the 3x3 footprint
        'entrance': list(entrance),
        'exit': list(exit_pos),
        'queue_tiles': entry_route['tiles'],
        'queue_anchor': entry_route['anchor'],
        'exit_path_tiles': exit_route['tiles'],
        'exit_anchor': exit_route['anchor'],
        'direction': 1,  # NORTH in generated Direction enum
        'auto_open': True,
        'min_cash_raw': 3000,
        'planned_path_tiles': score,
    }


def cached_flat_candidate(survey, x, y, cache):
    """Reuse exact 3x3 route geometry only if all relevant clear/path bits match.

    Outward access starts at most four tiles from origin; BFS examines at most
    12 further tiles (including final anchor). Every dependency is within this
    rectangle. Fresh native survey still occurs; this is not stale map reuse.
    """
    if not survey.cleared_rect(x,y,3,3):return None
    z=survey.cells[x,y].surface_z
    lo=max(0,x-14);hi=x+16; bitmask=(1<<(hi-lo+1))-1
    clear,paths=survey.geometry_rows
    c=clear.get(z,{});p=paths.get(z,{})
    signature=(z,lo,tuple(((c.get(row,0)>>lo)&bitmask,(p.get(row,0)>>lo)&bitmask) for row in range(y-14,y+17)))
    key=(x,y); prior=cache.get(key)
    if prior is not None and prior[0]==signature:return deepcopy(prior[1])
    result=_flat_candidate(survey,x,y)
    cache[key]=(signature,deepcopy(result))
    return result


def plan_construction(survey: Survey, *, cash_raw: int, cash_reserve_raw: int=2000,
                      max_per_kind: int=4,
                      anchor_reachable: Callable[[tuple[int, int]], bool] | None = None,
                      max_native_anchor_checks: int = 24, flat_cache=None
                      ) -> list[dict[str,Any]]:
    """Map-informed candidates; unverified until native construction succeeds."""
    if cash_raw < cash_reserve_raw:
        return []
    if max_per_kind < 1:
        raise ValueError('max_per_kind must be >= 1')
    suggestions = []
    seen = set()
    active_paths = sorted(p for p in survey.reachable_paths if p in survey.cells)
    for path in active_paths:
        for target in neighbours(path):
            if not survey.is_clear(target) or target in seen:
                continue
            z = survey.cells[target].surface_z
            if not _matches_normal_path_height(survey, path, z):
                continue
            if anchor_reachable is not None and not anchor_reachable(path):
                continue
            seen.add(target)
            suggestions.append({
                'kind': 'path_line',
                'args': {'start': list(target), 'end': list(target), 'queue': False, 'path_anchor': list(path),
                         'min_cash_raw': cash_reserve_raw},
                'notes': 'One-tile normal path expansion near the main network',
            })
            suggestions.append({
                'kind': 'stall_build',
                'args': {'object_path': 'RideObjects.stall.BURGER_BAR',
                         'tile': list(target), 'direction': direction_to(target, path), 'path_anchor': list(path),
                         'auto_open': True, 'min_cash_raw': cash_reserve_raw},
                'notes': 'Shop faces an existing main-network path; reachability not yet tested',
            })
            if sum(x['kind']=='path_line' for x in suggestions) >= max_per_kind:
                break
        if sum(x['kind']=='path_line' for x in suggestions) >= max_per_kind:
            break

    # Prefer connected, low-cost flat ride sites, not merely clear footprints.
    flat_options = []
    x1, y1, x2, y2 = survey.area
    for y in range(y1, y2-1):
        for x in range(x1, x2-1):
            result = _flat_candidate(survey, x, y) if flat_cache is None else cached_flat_candidate(survey,x,y,flat_cache)
            if result is not None:
                result['min_cash_raw'] = max(3000, cash_reserve_raw)
                flat_options.append(result)
    survey.diagnostics['geometric_connected_flat_candidates']=len(flat_options)
    flat_options.sort(key=lambda a: (a['planned_path_tiles'], a['tile']))
    accepted_flat = 0
    probed_anchors: set[tuple[int, int]] = set()
    for item in flat_options:
        # Coordinate-adjacent paths are NOT proof that they connect to the park
        # entrance. The optional callback uses native pyrct2 walking-edge BFS.
        if anchor_reachable is not None:
            qanchor = tuple(item['queue_anchor'])
            eanchor = tuple(item['exit_anchor'])
            new_anchors = {qanchor, eanchor} - probed_anchors
            if len(probed_anchors) + len(new_anchors) > max_native_anchor_checks:
                break  # Avoid thousands of expensive live bridge path queries.
            probed_anchors.update(new_anchors)
            if not (anchor_reachable(qanchor) and anchor_reachable(eanchor)):
                continue
        suggestions.append({
            'kind': 'flat_ride_build', 'args': item,
            'notes': 'Planned ride; existing anchor paths are park-reachable when native checking enabled. New queue/exit connections still need live verification.',
        })
        accepted_flat += 1
        if accepted_flat >= max_per_kind:
            break

    survey.diagnostics['accepted_flat_candidates']=accepted_flat
    counts = defaultdict(int)
    final = []
    for obj in suggestions:
        kind = obj['kind']
        counts[kind] += 1
        if counts[kind] > max_per_kind:
            continue
        obj['name'] = f'candidate_{kind}_{counts[kind]:02d}'
        obj['enabled'] = False
        obj['tested'] = False
        final.append(obj)
    return final

def native_park_path_checker(game):
    """Read-only reachability predicate using pyrct2's actual path-edge BFS.

    This rejects candidate anchors that merely belong to a large group of
    adjacent path coordinates but cannot lead to the park entrance.
    If the installed client cannot evaluate reachability, raise rather than
    silently accept candidate placements.
    """
    from functools import lru_cache
    from pyrct2.world import Tile

    try:
        entrances = list(game.park.entrances)
    except Exception as exc:
        raise MapQueryUnavailable(f'Cannot retrieve park entrances: {exc}') from exc
    if not entrances:
        raise MapQueryUnavailable('No park entrances were returned by pyrct2')

    @lru_cache(maxsize=4096)
    def reachable(path_tile: tuple[int, int]) -> bool:
        start = Tile(*path_tile)
        try:
            return any(game.paths.is_connected(start, e.arrival_tile) for e in entrances)
        except Exception as exc:
            raise MapQueryUnavailable(
                f'Native path reachability failed at {path_tile}: {type(exc).__name__}: {exc}'
            ) from exc

    reachable.cache_stats = reachable.cache_info  # Convenience for report statistics
    return reachable


def diagnose_flat_ride_access(game, args: dict, ride_id: int | None) -> dict:
    """Collect read-only evidence showing which part of guest access failed.

    Intentionally diagnostic-only: NEVER call this proof of guest boarding.
    RideEntity's private helper is inspected only for troubleshooting because
    its public reachability methods do not report the failed sub-check.
    """
    from pyrct2.world import Tile

    info: dict = {'ride_id': ride_id, 'queue_tiles': args.get('queue_tiles'),
                  'queue_anchor': args.get('queue_anchor'),
                  'exit_anchor': args.get('exit_anchor')}

    def safe(label, callback):
        try:
            info[label] = callback()
        except Exception as exc:
            info[label] = f'ERROR {type(exc).__name__}: {exc}'[:240]

    try:
        checker = native_park_path_checker(game)
        safe('queue_anchor_park_reachable', lambda: checker(tuple(args['queue_anchor'])))
        safe('exit_anchor_park_reachable', lambda: checker(tuple(args['exit_anchor'])))
    except Exception as exc:
        info['park_reachability_error'] = f'{type(exc).__name__}: {exc}'[:240]

    queue_tiles = args.get('queue_tiles', [])
    if queue_tiles:
        safe('queue_reaches_anchor', lambda: game.paths.is_connected(
            Tile(*queue_tiles[0]), Tile(*args['queue_anchor'])
        ))
        safe('queue_path_elements', lambda: [
            {k: e.get(k) for k in ('type', 'baseZ', 'edges', 'isQueue', 'ride')}
            for e in _tile_elements(game, queue_tiles[0])
            if e.get('type') == 'footpath'
        ])

    def ride_access():
        ride = game.rides.get(ride_id)
        if ride is None:
            return {'error': 'Created ride could not be retrieved'}
        entry_info = ride._ride_path_info(ride.entrance)
        if entry_info is None:
            return {'error': 'Ride entrance coordinates were not readable'}
        path_tile, required_edge = entry_info
        return {
            'expected_path_tile': [path_tile.x, path_tile.y],
            'required_path_edge': int(required_edge),
            'entrance_path_tile_correct': [path_tile.x, path_tile.y] == queue_tiles[0]
                                         if queue_tiles else False,
            'path_edge_present': ride._has_path_at(path_tile, required_edge),
            'entrance_park_reachable': ride.is_entrance_reachable(),
            'exit_park_reachable': ride.is_exit_reachable(),
        }

    safe('ride_access', ride_access)
    return info


def _tile_elements(game, tile: list[int]):
    raw=query(game,'get_tile',{'x':tile[0],'y':tile[1]})
    if not isinstance(raw,dict) or not isinstance(raw.get('elements'),list):
        return []
    return raw['elements']


def _path_neighbour(game, p:list[int], *, require_queue: bool | None=None) -> bool:
    for nbr in neighbours(tuple(p)):
        if nbr[0]<0 or nbr[1]<0:
            continue
        try:
            elements=_tile_elements(game,list(nbr))
        except MapQueryUnavailable:
            continue
        for e in elements:
            if e.get('type')!='footpath' or e.get('isGhost'):
                continue
            if require_queue is None or bool(e.get('isQueue',False))==require_queue:
                return True
    return False


def validate_construction_postcondition(game, kind: str, args: dict, result: dict,
                                        before_ride_ids: set[int] | None=None) -> tuple[bool,str]:
    """Confirm mutation and *some* accessibility conditions after building.

    OpenRCT2's game action is the final check on legal construction. A nearby
    path proves adjacency only, not long-distance guest pathfinding.
    """
    if kind=='path_line':
        a,b=args['start'],args['end']
        if a!=b:
            return False,'Multi-tile paths require checking every tile'
        built=any(e.get('type')=='footpath' and not e.get('isGhost',False)
                  for e in _tile_elements(game,a))
        return built, 'Footpath element observed' if built else 'No footpath element observed'
    if kind in ('stall_build','flat_ride_build'):
        rides=query(game,'rides')
        if not isinstance(rides,list):return False,'rides query is not a list'
        new_rides={r['id']:r for r in rides if r['id'] not in (before_ride_ids or set())}
        rid=result.get('ride_id')
        if rid not in new_rides:
            return False,f'New ride ID {rid!r} not confirmed'
        if kind=='stall_build':
            open_expected=bool(args.get('auto_open',False))
            if open_expected and new_rides[rid].get('status')!='open':
                return False,'Stall created but was not open'
            site=args['tile']
            if not _path_neighbour(game,site,require_queue=False):
                return False,'Stall placed, but no adjacent normal footpath'
            return True,'Stall created and open (if requested); adjacent normal path confirmed; complete guest access not proven'
        # Stations are separate from QUEUE paths and EXIT footpaths.
        ent=args['entrance']; exit_tile=args['exit']
        ent_els=_tile_elements(game,ent); exit_els=_tile_elements(game,exit_tile)
        ent_ok=any(e.get('type')=='entrance' and e.get('ride')==rid for e in ent_els)
        exit_ok=any(e.get('type')=='entrance' and e.get('ride')==rid for e in exit_els)
        if not (ent_ok and exit_ok):
            return False,'Flat ride built, but entrance/exit station elements not confirmed'
        if args.get('auto_open',False) and new_rides[rid].get('status')!='open':
            return False,'Flat ride stations placed but ride did not open'
        if not args.get('queue_tiles'):
            return False,'Ride built, but queue route is absent'
        for tile in args['queue_tiles']:
            if not any(e.get('type')=='footpath' and e.get('isQueue') is True
                       and not e.get('isGhost') for e in _tile_elements(game,tile)):
                return False,f'Queue missing at tile {tile}'
        for tile in args.get('exit_path_tiles', []):
            if not any(e.get('type')=='footpath' and not e.get('isQueue',False)
                       and not e.get('isGhost') for e in _tile_elements(game,tile)):
                return False,f'Exit path missing at tile {tile}'
        try:
            # Existing pyrct2 implementation checks actual walking edges and
            # reachability to a park entrance, unlike simple path adjacency.
            ride = game.rides.get(rid)
            if ride is None:
                return False, 'Ride disappeared from typed ride query'
            if not ride.is_entrance_reachable():
                return False,'Queue exists but ride entrance is not park-reachable'
            if not ride.is_exit_reachable():
                return False,'Exit path exists but ride exit is not park-reachable'
        except Exception as exc:
            return False, f'Connectivity cannot be confirmed by pyrct2: {type(exc).__name__}: {exc}'[:240]
        return True, 'Both ride access paths reachable from park entrances; guest use not yet observed'
    return False,'Unsupported postcondition category'


def spatial_precondition(game, kind: str, args: dict) -> bool:
    """Fail-closed geometry checks before the native construction action.

    The engine remains final authority. A connected ride must have a full
    footprint, two station access tiles, and planned queue/exit tiles that
    remain flat, empty, owned and cardinally continuous to existing paths.
    """
    if kind not in {'path_line','stall_build','flat_ride_build'}:
        return True
    try:
        if kind == 'path_line':
            start, end = map(tuple, (args['start'], args['end']))
            if start[0] != end[0] and start[1] != end[1]:
                return False
            points = {
                (x,y)
                for x in range(min(start[0],end[0]),max(start[0],end[0])+1)
                for y in range(min(start[1],end[1]),max(start[1],end[1])+1)
            }
        elif kind == 'stall_build':
            points = {tuple(args['tile'])}
        else:
            ax,ay = args['tile']
            footprint = {(x,y) for x in range(ax-1,ax+2)
                               for y in range(ay-1,ay+2)}
            entrance = tuple(args['entrance'])
            exit_tile = tuple(args['exit'])
            queue_tiles = [tuple(p) for p in args.get('queue_tiles', [])]
            exit_tiles = [tuple(p) for p in args.get('exit_path_tiles', [])]
            queue_anchor = tuple(args['queue_anchor'])
            exit_anchor = tuple(args['exit_anchor'])
            if not queue_tiles or not exit_tiles and exit_anchor == exit_tile:
                return False
            points = footprint | {entrance, exit_tile} | set(queue_tiles) | set(exit_tiles)
            # A station access building must be outside but adjacent to the ride.
            if entrance in footprint or exit_tile in footprint or entrance == exit_tile:
                return False
            if not any(is_cardinal_neighbour(entrance,f) for f in footprint):
                return False
            if not any(is_cardinal_neighbour(exit_tile,f) for f in footprint):
                return False
            if len(points) != len(footprint) + 2 + len(queue_tiles) + len(exit_tiles):
                return False  # Avoid path and station/footprint overlap.
            if not is_cardinal_neighbour(entrance, queue_tiles[0]):
                return False
            if not all(is_cardinal_neighbour(a,b) for a,b in zip(queue_tiles,queue_tiles[1:])):
                return False
            if not is_cardinal_neighbour(queue_tiles[-1], queue_anchor):
                return False
            if exit_tiles:
                if not is_cardinal_neighbour(exit_tile,exit_tiles[0]):
                    return False
                if not all(is_cardinal_neighbour(a,b) for a,b in zip(exit_tiles,exit_tiles[1:])):
                    return False
                if not is_cardinal_neighbour(exit_tiles[-1], exit_anchor):
                    return False
            elif not is_cardinal_neighbour(exit_tile,exit_anchor):
                return False
            for anchor in (queue_anchor,exit_anchor):
                els=_tile_elements(game,list(anchor))
                if not any(e.get('type')=='footpath' and not e.get('isQueue',False)
                           and not e.get('isGhost',False) for e in els):
                    return False
        x1=min(x for x,y in points); y1=min(y for x,y in points)
        x2=max(x for x,y in points); y2=max(y for x,y in points)
        response=query(game,'get_tiles',{'x1':x1,'y1':y1,'x2':x2,'y2':y2})
        if not isinstance(response,list): return False
        cells={(r['x'],r['y']):MapCell(r['x'],r['y'],tuple(r['elements']))
               for r in response if isinstance(r,dict) and isinstance(r.get('elements'),list)}
        if not points.issubset(cells):
            return False
        if not all(cells[p].owned_flat_clear for p in points):
            return False
        z={cells[p].surface_z for p in points}
        if len(z)!=1:return False
        if kind=='flat_ride_build':
            for anchor in (queue_anchor,exit_anchor):
                els=_tile_elements(game,list(anchor))
                if not any(e.get('baseZ') in z and e.get('type')=='footpath'
                           and not e.get('isQueue',False) for e in els):
                    return False
        return True
    except (MapQueryUnavailable,KeyError,TypeError,ValueError,IndexError) as exc:
        from bridge.compact_rides import has_reader, is_transport_error
        if has_reader(game) and is_transport_error(exc): raise
        return False
