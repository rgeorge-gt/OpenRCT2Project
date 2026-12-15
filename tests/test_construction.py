import pytest
from gameplay.construction import (
    MapCell, MapQueryUnavailable, survey_park,plan_construction,
    spatial_precondition,validate_construction_postcondition,
    direction_to,is_cardinal_neighbour
)


def surface(x=0,y=0,owned=True,slope=0):
    return {'type':'surface','baseZ':80,'slope':slope,'waterHeight':0,'hasOwnership':owned}


class FakeMap:
    def __init__(self, owned=True):
        self.owned=owned
        self.calls=[]
    def execute(self,ep,params=None):
        self.calls.append((ep,params))
        if ep=='get_map_size': return {'success':True,'payload':{'x':60,'y':60}}
        if ep=='get_elements_by_type':
            return {'success':True,'payload':[
                {'tileX':x,'tileY':30,'isQueue':False,'baseZ':80}
                for x in range(24,35)]}
        if ep=='get_tiles':
            return {'success':True,'payload':[
                {'x':x,'y':y,'elements':[
                    surface(owned=self.owned) if (x,y) not in {(26,30),(27,30),(28,30)} else surface(),
                    *([{'type':'footpath','isQueue':False,'baseZ':80}] if y==30 and 24<=x<35 else [])
                ]}
                for x in range(params['x1'],params['x2']+1)
                for y in range(params['y1'],params['y2']+1)]}
        if ep=='get_tile':
            return {'success':True,'payload':{'x':params['x'],'y':params['y'],
                                            'elements':[surface(),{'type':'footpath','isQueue':False}]}}
        if ep=='rides':return {'success':True,'payload':[{'id':9,'name':'New Stall'}]}
        return {'success':False,'error':'unsupported'}


def test_read_only_survey_and_candidates():
    game=FakeMap()
    s=survey_park(game,radius=6)
    assert len(s.cells)>0
    assert len(s.reachable_paths)==11
    candidates=plan_construction(s,cash_raw=7225,max_per_kind=2)
    assert {'path_line','stall_build','flat_ride_build'} & {x['kind'] for x in candidates}
    assert all(not x['enabled'] and not x['tested'] for x in candidates)
    assert not any(ep.startswith('land') or ep.endswith('place') for ep,_ in game.calls)


def test_cash_floor_blocks_suggestions():
    s=survey_park(FakeMap(),radius=5)
    assert plan_construction(s,cash_raw=1999,cash_reserve_raw=2000)==[]


def test_unowned_tiles_are_ineligible():
    game=FakeMap(owned=False)
    survey=survey_park(game,radius=5)
    suggestions=plan_construction(survey,cash_raw=8000)
    assert not suggestions
    assert not spatial_precondition(game,'stall_build',{'tile':[31,31]})


def test_surface_slope_rejects_placement():
    s=MapCell(1,2,(surface(slope=1),))
    assert not s.owned_flat_clear
    assert MapCell(1,2,(surface(), {'type':'track'})).owned_flat_clear is False


def test_direction_requires_adjacent():
    assert direction_to((4,4),(4,3))==3
    assert direction_to((4,4),(5,4))==2
    assert is_cardinal_neighbour((4,4),(3,4))
    with pytest.raises(ValueError):direction_to((4,4),(6,4))


def test_single_path_postcondition():
    ok,msg=validate_construction_postcondition(
        FakeMap(),'path_line',{'start':[26,29],'end':[26,29]},{})
    assert ok and 'Footpath' in msg


def test_stall_built_not_connected():
    ok,msg=validate_construction_postcondition(
        FakeMap(),'stall_build',{'tile':[20,20]},{'ride_id':9},{4,5})
    assert ok and 'not proven' in msg
    bad,_=validate_construction_postcondition(
        FakeMap(),'stall_build',{'tile':[20,20]},{'ride_id':5},{4,5})
    assert not bad


def test_missing_endpoint_explains_failure():
    with pytest.raises(MapQueryUnavailable):
        survey_park(type('Bad',(object,),{'execute':lambda *args: {'success':False}})())


def test_flat_ride_plan_contains_separate_queue_and_exit_paths():
    from gameplay.construction import Survey, _flat_candidate, route_to_main_path
    # Flat owned park, main path at y=5. A prospective ride occupies x=6..8,y=8..10.
    cells = {
        (x, y): MapCell(x, y, (surface(),))
        for x in range(1, 17) for y in range(1, 16)
    }
    paths = {
        (x, 5): [{'type':'footpath', 'baseZ':80, 'isQueue':False}]
        for x in range(1,17)
    }
    survey = Survey((18,18),(1,1,16,15),cells,paths,frozenset(paths))
    candidate = _flat_candidate(survey, 6, 8)
    assert candidate is not None
    assert candidate['tile'] == [7,9]  # library expects center, not corner
    assert candidate['queue_tiles']
    assert candidate['queue_anchor'][1] == 5
    assert candidate['exit_anchor'][1] == 5
    assert set(map(tuple,candidate['queue_tiles'])).isdisjoint(
        map(tuple,candidate['exit_path_tiles'])
    )
    assert candidate['entrance'] != candidate['exit']
    assert candidate['planned_path_tiles'] >= 1


def test_flat_route_rejects_unowned_or_impossible_approach():
    from gameplay.construction import Survey, route_to_main_path
    cells={(x,y):MapCell(x,y,(surface(owned=x!=4),))
           for x in range(1,9) for y in range(1,9)}
    paths={(4,2):[{'type':'footpath', 'baseZ':80, 'isQueue':False}]}
    survey=Survey((10,10),(1,1,8,8),cells,paths,frozenset(paths))
    # The only intended direct path is unowned, so can't build a queue there.
    assert route_to_main_path(survey,(4,4),80,max_new_tiles=2,require_new_path=True) is None


def test_native_reachability_filters_flat_ride_candidates():
    from gameplay.construction import Survey, _flat_candidate
    cells={(x,y):MapCell(x,y,(surface(),)) for x in range(1,17) for y in range(1,16)}
    paths={(x,5):[{'type':'footpath','baseZ':80,'isQueue':False}] for x in range(1,17)}
    survey=Survey((18,18),(1,1,16,15),cells,paths,frozenset(paths))
    assert _flat_candidate(survey,6,8) is not None
    blocked=plan_construction(survey,cash_raw=8000,max_per_kind=3,
                              anchor_reachable=lambda anchor: False)
    assert not any(x['kind']=='flat_ride_build' for x in blocked)
    allowed=plan_construction(survey,cash_raw=8000,max_per_kind=3,
                              anchor_reachable=lambda anchor: True)
    assert any(x['kind']=='flat_ride_build' for x in allowed)
    limited=plan_construction(survey,cash_raw=8000,max_per_kind=3,
                              anchor_reachable=lambda anchor: True,
                              max_native_anchor_checks=0)
    assert not any(x['kind']=='flat_ride_build' for x in limited)
