from types import SimpleNamespace
from agents.feasibility import FeasibilityPolicy
from gameplay.catalog import ActionSpec


def env():
    specs=[ActionSpec('wait','wait'),ActionSpec('hire_mechanic','staff_hire',{'staff_type':'mechanic'}),ActionSpec('hire_handyman','staff_hire',{'staff_type':'handyman'}),ActionSpec('borrow','loan_borrow',{'amount':10000}),ActionSpec('build_merry_go_round_0','flat_ride_build',{'object_path':'RideObjects.gentle.MERRY_GO_ROUND'}),ActionSpec('build_drinks_stall','stall_build'),ActionSpec('build_restroom','stall_build'),ActionSpec('build_donut_shop','stall_build'),ActionSpec('demolish','ride_demolish'),ActionSpec('fire','staff_fire'),ActionSpec('marketing','marketing_park'),ActionSpec('close','ride_status',{'status':'closed'})]
    s=dict(cash=7225,bank_loan=100000,max_bank_loan=350000,guests=132,rating=817,ticks=29753,suggested_guest_maximum=185,date={'monthsElapsed':1},rides=[dict(ride_id=1,name='Pirate Ship',classification='ride',status='open',prices_raw=[15])],finance={'staff':[],'maintenance_rides':{}},guest_happiness={'mean_happiness':200},research={'funding':2})
    return SimpleNamespace(last_snapshot=s,_resolved_specs=specs,steps=0,_recent_ride_customers={})


def test_staff_mask_and_no_destructive_actions():
    e=env();p=FeasibilityPolicy('growth');mask=[True]*12
    assert p.choose(e,mask)==1
    mask[1]=False;assert p.choose(e,mask)==2
    mask=[True]+[False]*7+[True,True,False,True]
    assert p.choose(e,mask)==0


def staffed(e):
    e.last_snapshot['finance']['staff']=[{'staff_type':'mechanic'},{'staff_type':'handyman'},{'staff_type':'handyman'}]


def test_loan_and_service():
    e=env();staffed(e);p=FeasibilityPolicy('growth');mask=[True]*12
    assert p.choose(e,mask)==3
    e.last_snapshot['cash']=25000
    assert p.choose(e,mask)==5


def test_build_and_marketing_when_services_available():
    e=env();staffed(e);p=FeasibilityPolicy('growth');e.last_snapshot['cash']=40000
    for j,n in enumerate(['Drinks Stall','Restroom','Doughnut Shop'],2):e.last_snapshot['rides'].append(dict(ride_id=j,name=n,classification='stall',status='open'))
    assert p.choose(e,[True]*12)==4
    e.last_snapshot['suggested_guest_maximum']=500
    e.last_snapshot['rides'] += [dict(ride_id=j,name='Ride',classification='ride',status='open') for j in [5,6]]
    assert p.choose(e,[True]*12)==10
    p.record(e._resolved_specs[10],{'action_error':None,'total_steps':1,'action_result':{}},e.last_snapshot)
    assert p.choose(e,[True]*12)!=10


def test_balanced_debt_cap():
    e=env();staffed(e);p=FeasibilityPolicy('balanced');e.last_snapshot['bank_loan']=220000
    assert p.choose(e,[True]*12)==0
