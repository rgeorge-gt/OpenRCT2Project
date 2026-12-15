"""Simple evaluation policies using the same action catalog as both RL agents."""
import numpy as np

def wait_policy(env):
    return 0

def random_legal_policy(env, rng):
    allowed = np.flatnonzero(env.get_action_mask())
    return int(rng.choice(allowed))

def price_first_policy(env):
    names = ['pirate_price_up', 'carousel_price_up', 'coaster_price_up']
    mask = env.get_action_mask()
    for wanted in names:
        for i, spec in enumerate(env.specs):
            if mask[i] and spec.name == wanted:
                return i
    return 0


def economic_heuristic_policy(env, mask=None):
    """Fixed, interpretable management baseline; no lookahead or hidden game writes.

    Prioritizes limited shop/ride price adjustments, inspections and necessary
    staffing. Avoids repeatedly firing staff or raising prices indefinitely.
    """
    mask = env.get_action_mask() if mask is None else mask
    s = env.last_snapshot or {}
    happiness = (s.get('guest_happiness') or {}).get('mean_happiness')
    rating = s.get('rating', 0)
    if happiness is not None and happiness < 170 or rating < 600:
        priority = ('hire_handyman', 'hire_mechanic', 'inspect_pirate_10min', 'wait')
    else:
        priority = ('shop_price_up', 'pirate_price_up', 'carousel_price_up',
                    'inspect_pirate_10min', 'wait')
    for name in priority:
        for idx, spec in enumerate(env.specs):
            if spec.name == name and mask[idx]:
                return idx
    return 0


def integrated_heuristic(env, mask, *, develop=True):
    """Transparent baseline; uses only the same legal action slots as RL."""
    s=env.last_snapshot; legal=[(i,a) for i,a in enumerate(env._resolved_specs) if mask[i]]
    staff=s['finance']['staff']; rides=s['rides']; cash=s['cash']
    def pick(predicate):
        return next((i for i,a in legal if predicate(a)), None)
    def by_kind(kind): return pick(lambda a:a.kind==kind)
    if s['rating']<650 or s['guests']>200 or env.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3'):
        for t,ratio in [('mechanic',8),('handyman',250)]:
            target=max(1,(len(rides) if t=='mechanic' else s['guests'])//ratio)
            if cash>(2000 if env.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3') else 8000) and sum(x['staff_type']==t for x in staff)<target:
                i=pick(lambda a:a.kind=='staff_hire' and a.args['staff_type']==t)
                if i is not None:return i
    if env.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3') and cash<10000:
        i=by_kind('loan_borrow')
        if i is not None:return i
    if develop:
        open_rides=sum(r['status']=='open' and r['classification']=='ride' for r in rides)
        cap=s.get('suggested_guest_maximum') or 0
        if s['guests']>=max(100,cap*.65) or open_rides<5:
            i=pick(lambda a:a.kind=='ride_status' and a.args.get('status')=='open')
            if i is not None:return i
            if cash<15000:
                i=by_kind('loan_borrow')
                if i is not None:return i
            if cash>=5000:
                i=by_kind('flat_ride_build')
                if i is not None:return i
                i=by_kind('path_line')
                if i is not None and env.steps%4==0:return i
        if cash>8000 and env.steps%8==0:
            i=by_kind('stall_build')
            if i is not None:return i
        if cash>20000 and env.steps%8==0:
            i=by_kind('marketing_park')
            if i is not None:return i
    if cash>25000:
        i=by_kind('loan_repay')
        if i is not None:return i
    if env.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3') and (s['rating']<650 or (s.get('guest_happiness',{}).get('mean_happiness') or 0)<170):
        i=pick(lambda a:a.kind in ('ride_price_delta','shop_price_delta') and a.args.get('delta_raw',0)<0)
        if i is not None:return i
    if env.steps%4==0:
        i=pick(lambda a:a.kind in ('ride_price_delta','shop_price_delta') and a.args.get('delta_raw',0)>0)
        if i is not None:return i
    return 0
