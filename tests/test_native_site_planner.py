"""Regression tests for actual native coordinate convention and site rejection.
Mock map records only: no claim of a live Crazy Castle build.
"""
from gameplay.construction import gate_reachable_paths, survey_park, plan_construction, survey_diagnostics


def path(x,y,z,edges,slope=None,queue=False):
    return dict(tileX=x,tileY=y,type='footpath',baseZ=z,edges=edges,
                slopeDirection=slope,isQueue=queue,isGhost=False)


class MapGame:
    def __init__(self,paths,gate=None):
        self.paths=paths
        self.gate=gate or dict(type='entrance',tileX=10,tileY=5,baseZ=80,
                              direction=1,object=2,sequence=0,isGhost=False)
    def tile(self,x,y):
        owned=y>5
        return dict(x=x,y=y,elements=[dict(type='surface',hasOwnership=owned,
            baseZ=80,slope=0,waterHeight=0,ownership=32 if owned else 0),
            *[p for p in self.paths if (p['tileX'],p['tileY'])==(x,y)]])
    def execute(self,ep,args=None):
        if ep=='get_map_size': val={'x':50,'y':50}
        elif ep=='get_elements_by_type': val=self.paths if args['type']=='footpath' else [self.gate]
        elif ep=='get_tile':val=self.tile(args['x'],args['y'])
        elif ep=='get_tiles':val=[self.tile(x,y) for x in range(args['x1'],args['x2']+1) for y in range(args['y1'],args['y2']+1)]
        else:raise AssertionError(ep)
        return dict(success=True,payload=val)


def test_actual_native_direction_and_reciprocal_edges():
    g=MapGame([path(10,4,80,2), # outside north/south convention trap
               path(10,6,80,8|2|4),path(10,7,80,8|2),path(10,8,80,8),
               path(11,6,80,0), # adjacent, but not linked
               path(11,7,80,1)])
    reached,d=gate_reachable_paths(g)
    assert set(reached)=={(10,6),(10,7),(10,8)}
    assert d['seed_paths']==1
    assert d['gate_sides'][0]['arrival']==[10,6]
    assert d['gate_sides'][0]['owned'] is True
    assert d['gate_sides'][1]['owned'] is False


def test_native_slope_and_stacked_path_height():
    g=MapGame([path(10,6,80,8|2),path(10,7,80,8|2,1),
               path(10,8,96,8|2),path(10,8,80,8|2),
               path(10,9,80,8),path(10,9,96,8)])
    reached,d=gate_reachable_paths(g)
    assert [r['baseZ'] for r in reached[(10,8)]]==[96]
    assert [r['baseZ'] for r in reached[(10,9)]]==[96]


def test_no_queue_or_unowned_gate_seed():
    g=MapGame([path(10,4,80,2),path(10,6,80,8,queue=True)])
    reached,d=gate_reachable_paths(g)
    assert not reached and d['seed_paths']==0


def test_survey_connected_network_and_geometry_evidence():
    g=MapGame([path(10,y,80,8|2) for y in range(6,31)])
    s=survey_park(g,radius=6,tile_batch=8,connected_network=True)
    assert s.area[3]>=36 and s.area[1]==1
    candidates=plan_construction(s,cash_raw=10000,max_per_kind=2,
                                 anchor_reachable=lambda p:p in s.reachable_paths)
    assert {c['kind'] for c in candidates}=={'flat_ride_build','stall_build','path_line'}
    d=survey_diagnostics(s)
    assert d['reachable_path_tiles']==25 and d['clear_3x3_footprints']>0
    assert d['accepted_flat_candidates']==2


def test_no_connected_paths_preserves_diagnostics():
    g=MapGame([path(10,4,80,2),path(10,6,80,0)])
    s=survey_park(g,radius=6,tile_batch=8,connected_network=True)
    assert not s.reachable_paths
    assert plan_construction(s,cash_raw=10000)==[]
    d=survey_diagnostics(s)
    assert d['seed_paths']==0 and d['owned_flat_clear']>0
