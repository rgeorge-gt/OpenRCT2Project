from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import pytest
from gameplay.catalog import read_catalog, ActionSpec
from gameplay.controller import legal_mask
from gameplay.construction import MapCell, Survey
from gameplay.path_development import plan_path_edits, removal_candidate, execute_path_edit
from rewards.integrated import integrated_reward_v2
from bridge.finance import CATEGORIES
from agents.q_learning import TabularQAgent
from test_native_site_planner import MapGame, path
from test_integrated_path_extension import PathGame
ROOT=Path(__file__).resolve().parents[1]

def state(cash=10000, loan=100000, rating=800, status='inProgress', guests=132):
    return dict(cash=cash,bank_loan=loan,guests=guests,rating=rating,scenario_status=status,
        guest_happiness={'mean_happiness':200},suggested_guest_maximum=500,
        finance={'ledger':{k:0 for k in CATEGORIES},'maintenance_rides':{}})

def test_catalog_retains_all_existing_slots():
    old=read_catalog(ROOT/'config/actions_integrated_native.json');new=read_catalog(ROOT/'config/actions_integrated_v2.json')
    assert len(old)==85 and len(new)==92 and new[:85]==old
    assert {s.kind for s in new[85:]}=={'path_expand','path_remove','path_reroute','path_amenity'}

def test_rating_decline_above_threshold_penalized():
    _,d=integrated_reward_v2(state(),state(rating=650),1024)
    assert d['components']['rating_change']<0 and d['components']['rating_deficit']==0

def test_borrowing_is_not_debt_adjusted_profit():
    _,d=integrated_reward_v2(state(),state(cash=20000,loan=110000),1024)
    assert d['components']['debt_adjusted_cash']==0 and d['components']['operating_profit']==0

def test_no_victory_bonus_for_meeting_thresholds_early():
    _,d=integrated_reward_v2(state(),state(guests=1500),1024)
    assert d['components']['native_victory']==0
    _,d=integrated_reward_v2(state(),state(guests=1500,status='completed'),1024)
    assert d['components']['native_victory']==1000

def test_time_penalties_scale_by_elapsed_ticks():
    a=state(cash=-1000,rating=500)
    r1,_=integrated_reward_v2(a,a,1024);r2,_=integrated_reward_v2(a,a,4096)
    assert 4*r1==pytest.approx(r2)

def test_capacity_bonus_is_net_not_construction_count():
    a=state(); b=deepcopy(a);b['suggested_guest_maximum']=600
    _,d1=integrated_reward_v2(a,b,1024);_,d2=integrated_reward_v2(b,a,1024)
    assert d1['components']['capacity']>0 and d1['components']['capacity']+d2['components']['capacity']==pytest.approx(0)

def test_negative_cash_recovery_actions_remain_available():
    class NoNetwork:
        def execute(self,*args):raise AssertionError('Mask should use validated snapshot')
    specs=[ActionSpec('wait','wait'),ActionSpec('borrow','loan_borrow',{'amount':10000}),ActionSpec('hire','staff_hire',{'staff_type':'mechanic','min_cash_raw':2000}),ActionSpec('price','ride_price_delta',{'ride_id':1,'delta_raw':-1})]
    snapshot={'native_cash':-1000,'native_park':{'bankLoan':100000,'maxBankLoan':200000},'compact_rides':{1:{'classification':'ride','status':'open','price':[10]}}}
    assert legal_mask(NoNetwork(),specs,snapshot,planned=True,recovery_actions=True)==[True,True,False,True]

def test_q_state_separates_staff_and_profit():
    a=TabularQAgent(92,22);x=[0.]*22;y=x.copy();y[17]=.2;y[20]=-1
    assert a.key(x)!=a.key(y)

def test_protect_queue_or_entrance_near_path():
    def cell(p,extra=()):return MapCell(*p,({'type':'surface','hasOwnership':True,'slope':0,'baseZ':80},*extra))
    p=(10,10); cells={n:cell(n) for n in [(9,10),(11,10),(10,9),(10,11)]};cells[p]=cell(p,[path(*p,80,1)])
    assert removal_candidate(cells,p)
    cells[(9,10)]=cell((9,10),[{'type':'entrance'}]);assert not removal_candidate(cells,p)

def test_remove_leaf_requires_native_reachability_preservation():
    g=PathGame(); g.rows=[path(10,6,80,8|2),path(10,7,80,8)]
    spec=ActionSpec('remove','path_remove',{'tile':[10,7],'z':80})
    assert execute_path_edit(g,spec)['removed_tiles']==[[10,7]]
    assert len(g.rows)==1 and g.paused

def test_path_planner_proposes_expansion_and_loaded_amenities():
    class G(MapGame):
        def execute(self,ep,args=None):
            if ep=='get_objects':return {'success':True,'payload':[{'identifier':'rct2.footpath_item.bench1','index':2}]}
            return super().execute(ep,args)
    from gameplay.construction import survey_park
    g=G([path(10,6,80,8|2),path(10,7,80,8)])
    s=survey_park(g,radius=6,tile_batch=8,connected_network=True)
    options,loaded=plan_path_edits(g,s)
    assert options['path_expand'] and options['path_remove'] and loaded=={'bench':2}

class GridGame(PathGame):
    """Mock native geometry: placement and removal update reciprocal edges."""
    def __init__(self, positions):
        super().__init__();self.rows=[path(*p,80,0) for p in positions];self.sync()
    def sync(self):
        from gameplay.construction import _NATIVE_DELTAS
        coords={(r['tileX'],r['tileY']) for r in self.rows}
        for r in self.rows:
            p=(r['tileX'],r['tileY']);r['edges']=sum(1<<i for i,(dx,dy) in enumerate(_NATIVE_DELTAS) if (p[0]+dx,p[1]+dy) in coords)
            if p==(10,6):r['edges']|=8
    def place(self,tile,queue):
        self.rows.append(path(tile.x,tile.y,80,0));self.sync();return SimpleNamespace(cost=120)
    def execute(self,ep,args=None):
        if ep=='footpathremove':
            self.rows=[r for r in self.rows if (r['tileX']*32,r['tileY']*32)!=(args['x'],args['y'])];self.sync();return {'success':True}
        return super().execute(ep,args)

def test_multitile_extension_and_connected_cost():
    g=GridGame([(10,6),(10,7)])
    a=ActionSpec('expand','path_expand',{'path_anchor':[10,7],'path_tiles':[[10,8],[10,9],[10,10]]})
    r=execute_path_edit(g,a);assert r['native_placement_cost_raw']==360 and len(r['path_tiles'])==3

def test_corner_reroute_replaces_bend_and_preserves_access():
    g=GridGame([(10,6),(10,7),(10,8),(11,8)])
    a=ActionSpec('reroute','path_reroute',{'tile':[10,8],'z':80,'path_anchor':[10,7],'path_tiles':[[11,7]],'other_anchor':[11,8]})
    result=execute_path_edit(g,a)
    assert result['removed_tiles']==[[10,8]] and result['path_tiles']==[[11,7]]
    from gameplay.construction import gate_reachable_paths
    assert set(gate_reachable_paths(g)[0])=={(10,6),(10,7),(11,7),(11,8)}

def test_remove_articulation_is_rejected_without_mutation():
    g=GridGame([(10,6),(10,7),(10,8)])
    a=ActionSpec('remove','path_remove',{'tile':[10,7],'z':80})
    with pytest.raises(ValueError,match='disconnect'):execute_path_edit(g,a)
    assert len(g.rows)==3
