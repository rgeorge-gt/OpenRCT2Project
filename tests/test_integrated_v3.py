from copy import deepcopy
import pytest
from bridge.finance import CATEGORIES
from rewards.integrated import integrated_reward_v3, integrated_reward_v2, debt_components, V2_WEIGHTS
from bridge.wall_budget import check_wall_budget


def state(cash=15000, loan=100000, status='inProgress'):
    return dict(cash=cash,bank_loan=loan,guests=132,rating=817,scenario_status=status,
        guest_happiness={'mean_happiness':200},suggested_guest_maximum=500,
        finance={'ledger':{k:0 for k in CATEGORIES},'maintenance_rides':{}})


def test_borrowing_not_profitable_by_reward_cycle():
    a=state();b=state(cash=25000,loan=110000)
    r,d=integrated_reward_v3(a,b,4096)
    assert d['components']['new_borrowing']==-5
    assert d['components']['debt_adjusted_cash']==0
    assert d['components']['excess_debt_time']==-.5
    r2,d2=integrated_reward_v3(b,a,4096)
    assert d2['components']['debt_repayment']==2.5 and r+r2<0


def test_excess_debt_time_invariant():
    a=debt_components(300000,300000,100000,1024)
    b=debt_components(300000,300000,100000,4096)
    assert a['excess_debt_time']*4==pytest.approx(b['excess_debt_time'])
    assert debt_components(100000,100000,100000,16384)['excess_debt_time']==0


def test_baseline_debt_reference_not_hardcoded():
    assert debt_components(210000,210000,200000,16384)['excess_debt_time']==-1


def test_financial_rescaling_and_preserved_terminal():
    a=state();b=state(cash=5000,status='failed');b['finance']['ledger']['wages']=-10000
    _,d=integrated_reward_v3(a,b,4096)
    assert d['components']['debt_adjusted_cash']==-4
    assert d['components']['operating_profit']==-4
    assert d['components']['native_failure']==-1000
    assert integrated_reward_v3(b,b,0)[1]['components']['native_failure']==0
    assert V2_WEIGHTS['debt_adjusted_cash']==12


def test_wall_budget(monkeypatch):
    monkeypatch.delenv('OPENRCT2_RL_DEADLINE_EPOCH',raising=False);check_wall_budget()
    monkeypatch.setenv('OPENRCT2_RL_DEADLINE_EPOCH','0')
    with pytest.raises(TimeoutError,match='Wall-clock budget'):check_wall_budget()
