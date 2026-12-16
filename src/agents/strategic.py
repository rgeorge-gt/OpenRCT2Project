"""Candidate management heuristic; never writes game state or changes legality.
Rules use measured state, not an assumed winning policy. All thresholds raw units.
"""
from collections import Counter
import numpy as np


def strategic_policy(env, mask, *, develop=True, stage='full'):
    s=env.last_snapshot; legal=[(i,a) for i,a in enumerate(env._resolved_specs) if mask[i]]
    cash=s['cash']; debt=s['bank_loan']; rating=s['rating']; guests=s['guests']; cap=s.get('suggested_guest_maximum') or 0
    staff=Counter(x['staff_type'] for x in s['finance']['staff']); rides=s['rides']
    byid={r['ride_id']:r for r in rides}; mechanics=s['finance']['maintenance_rides']
    profit=getattr(env,'_recent_profit_rate',0.)
    step=env.steps
    def pick(pred):return next((i for i,a in legal if pred(a)),None)
    def kind(k,**kwargs):return pick(lambda a:a.kind==k and all(a.args.get(x)==v for x,v in kwargs.items()))
    def choose(*values):return next((v for v in values if v is not None),None)
    def target_price(a):
        r=byid.get(a.args.get('ride_id'),{}); prices=r.get('prices_raw') or []
        slot=a.args.get('item_slot',0)
        return prices[slot] if slot<len(prices) and isinstance(prices[slot],int) else None
    ride_count=sum(r['classification']=='ride' for r in rides)
    # Start from necessary service coverage, then reduce discretionary expenditure.
    for t,desired in [('mechanic',max(1,(ride_count+9)//10)),('handyman',max(1,(guests+249)//250))]:
        if staff[t]<desired and cash>=2000:
            i=kind('staff_hire',staff_type=t)
            if i is not None:return i
    if profit<0 and cash<20000:
        i=kind('research_funding',funding=0)
        if i is not None:return i
    # Emergency borrowing only for staffing/solvency, not arbitrary expansion.
    if cash<2000 and debt<150000 and (staff['mechanic']==0 or staff['handyman']==0 or cash<0):
        i=kind('loan_borrow')
        if i is not None:return i
    # Open existing attractions before adding more. Failed native operations are still logged.
    if step%4==0 and cash>=2000:
        i=choose(kind('ride_status',status='open'),kind('shop_status',status='open'),kind('facility_status',status='open'))
        if i is not None:return i
    if step%4==1:
        i=pick(lambda a:a.kind=='ride_inspection' and a.args.get('interval')==0 and
               (mechanics.get(str(a.args.get('ride_id')),{}).get('downtime') or 0)>5)
        if i is not None:return i
    if cash>=30000 and debt>0 and profit>=0:
        i=kind('loan_repay')
        if i is not None:return i
    happiness=s.get('guest_happiness',{}).get('mean_happiness')
    demand=getattr(env,'_recent_ride_customers',{})
    if step%4==2:
        if rating<650 or (happiness is not None and happiness<170):
            i=pick(lambda a:a.kind in ('ride_price_delta','shop_price_delta') and a.args.get('delta_raw',0)<0 and (target_price(a) or 0)>15 and demand.get(a.args.get('ride_id'),0)<=1)
        else:
            i=pick(lambda a:a.kind in ('ride_price_delta','shop_price_delta') and a.args.get('delta_raw',0)>0 and target_price(a) is not None and target_price(a)<30 and demand.get(a.args.get('ride_id'),0)>=3)
        if i is not None:return i
    # Slow, cash-funded expansion, only when demand approaches native capacity.
    if develop and stage in ('development','full') and cash>=25000 and profit>=0 and rating>=650 and guests>=max(100,.7*cap):
        if step%16==0:
            i=kind('flat_ride_build')
            if i is not None:return i
        if step%16==8 and sum(r['classification']=='stall' for r in rides)<max(2,guests//150):
            i=kind('stall_build')
            if i is not None:return i
    return 0


def guided_action(agent,obs,mask,env,progress,stage):
    # Guided decisions are part of the behavior policy only. Evaluation is learned-only.
    h=.60-.50*progress; r=.30-.20*progress
    if not getattr(env,"heuristic_probe_passed",True): h=min(h,.20)
    draw=agent.rng.random()
    if draw<h:return strategic_policy(env,mask,stage=stage), 'heuristic'
    if draw<h+r:
        # Sample action families, not template multiplicity. All legal families
        # retain nonzero probability, including construction and demolition.
        groups={}
        for i in np.flatnonzero(mask):groups.setdefault(env.specs[int(i)].kind,[]).append(int(i))
        names=list(groups); weights=[]
        for k in names:
            destructive=k in ('ride_demolish','shop_demolish','staff_fire','path_remove')
            development=k in ('flat_ride_build','stall_build','path_line','path_expand','path_reroute')
            w=.2 if destructive else .35 if development and stage in ('stabilize','operations') else 1.
            if k in ('staff_hire','ride_status','ride_inspection') and stage=='stabilize':w=2.
            weights.append(w)
        weights=np.asarray(weights);kind=names[int(agent.rng.choice(len(names),p=weights/weights.sum()))]
        return int(agent.rng.choice(groups[kind])), 'random_family'
    return agent.act(obs,mask,training=False), 'learned'


def curriculum_plan():
    # Native months (8 per scenario year). Stage lengths in ticks from baseline.
    # All 92 actions remain legal under the ordinary environment mask.
    return [('stabilize',32768),('operations',131072),('development',262144)]
