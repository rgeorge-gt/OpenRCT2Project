from pathlib import Path
from gameplay.catalog import read_catalog, ActionSpec
from gameplay.integrated import resolve_targets, demolish
from rewards.integrated import integrated_reward
from bridge.finance import CATEGORIES
from agents.q_learning import TabularQAgent
from bridge.accelerated import advance_native
import pytest

ROOT=Path(__file__).resolve().parents[1]

def test_integrated_catalog_development_and_management():
    specs=read_catalog(ROOT/'config/actions_integrated_native.json')
    kinds={a.kind for a in specs if a.enabled}
    assert {'flat_ride_build','stall_build','ride_demolish','shop_demolish','path_line','loan_borrow','loan_repay','staff_fire','ride_status','marketing_park'} <= kinds
    assert 'tracked_ride_station' not in kinds
    assert all(not a.tested for a in specs if a.kind in ('flat_ride_build','stall_build','ride_demolish','shop_demolish'))

def test_target_changes_after_demolition_and_build():
    spec=ActionSpec('sell','ride_demolish',{'target_class':'ride','target_rank':0})
    row=lambda i,cls,profit:dict(ride_id=i,classification=cls,status='open',total_profit_raw=profit)
    assert resolve_targets([spec],{'rides':[row(5,'ride',20),row(9,'ride',-100)]})[0].args['ride_id']==9
    assert resolve_targets([spec],{'rides':[row(5,'ride',20),row(7,'stall',-100)]})[0].args['ride_id']==5
    assert not resolve_targets([spec],{'rides':[]})[0].enabled

def state(cash,guests=132,status='inProgress',loan=100000):
    return dict(cash=cash,bank_loan=loan,guests=guests,rating=800,scenario_status=status,guest_happiness={'mean_happiness':200},finance={'ledger':{k:0 for k in CATEGORIES}})

def test_magnitude_reward_does_not_reward_large_net_cash_loss():
    a,b,c=state(1000),state(1010),state(10)
    r1,_=integrated_reward(a,b,4096);r2,_=integrated_reward(b,c,4096)
    direct,_=integrated_reward(a,c,8192)
    assert r1+r2==pytest.approx(direct) and direct<0
    _,bd=integrated_reward(a,state(11000,loan=110000),4096)
    assert bd['components']['debt_adjusted_cash']==0

def test_victory_only_native_status():
    _,parts=integrated_reward(state(1000),state(1000,1500),4096)
    assert parts['components']['native_victory']==0
    _,parts=integrated_reward(state(1000),state(1000,1500,'completed'),4096)
    assert parts['components']['native_victory']>0

def test_native_q_shape_and_mask():
    q=TabularQAgent(67,17)
    assert len(q.key([0]*17))==17
    assert q.act([0]*17,[True]+[False]*66,training=False)==0

class TickGame:
    def __init__(self,delta):self.ticks=100;self.delta=delta;self.paused=True
    def get_status(self):return {'payload':{'paused':self.paused}}
    def execute(self,k,args=None):
        if k=='date':return {'success':True,'payload':{'ticksElapsed':self.ticks}}
        return {'success':True,'payload':'inProgress'}
    def advance_ticks(self,n):self.ticks+=n+self.delta;return {'success':True}

def test_scheduler_measures_real_delta(tmp_path,monkeypatch):
    marker=tmp_path/'advance';monkeypatch.setenv('OPENRCT2_RL_FAST_MARKER',str(marker))
    assert advance_native(TickGame(1),4096,scheduler=True)==4096
    assert not marker.exists()
    with pytest.raises(RuntimeError):advance_native(TickGame(40),4096,scheduler=True)
    assert not marker.exists()

def test_patch_is_fail_closed_and_idempotent():
    import runpy
    ns=runpy.run_path(str(ROOT/'scripts/patch_fast_engine.py'))
    fixture='#include <chrono>\n'+ns['ANCHOR']
    result=ns['patch'](fixture)
    assert 'Tick();' in result and 'GameIsNotPaused()' in result and ns['patch'](result)==result
    with pytest.raises(ValueError):ns['patch']('not the pinned source')
