"""Scripted gameplay candidates for capability testing, not learned policies.
Only select existing, currently legal catalog slots. No state writes or cheats.
"""
from collections import Counter
from math import ceil


class FeasibilityPolicy:
    def __init__(self, profile):
        if profile not in ('growth','balanced'):
            raise ValueError(profile)
        self.profile = profile
        self.last = {}
        self.built = Counter()
        self.why = ''
        self.last_build_step = -100
        self.customers = Counter()
        self.price_age = Counter()
        self.history = []

    def record(self, spec, info, snapshot):
        key = self.key(spec)
        self.last[key] = snapshot['ticks']
        if not info['action_error'] and info.get('action_result',{}).get('built'):
            self.built[spec.args.get('object_path','')] += 1
        if spec.kind in ('flat_ride_build','stall_build'):
            self.last_build_step = info['total_steps']

    @staticmethod
    def key(spec):
        a=spec.args
        if spec.kind in ('ride_price_delta','shop_price_delta'):
            return ('price',a.get('ride_id'),a.get('item_slot',0))
        if spec.kind in ('ride_status','shop_status','facility_status'):
            return ('open',a.get('ride_id'))
        if spec.kind == 'marketing_park': return ('marketing',)
        if spec.kind in ('flat_ride_build','stall_build'):
            return ('build',spec.name)
        return (spec.kind,spec.name,a.get('ride_id'))

    def choose(self, env, mask):
        s=env.last_snapshot; tick=s['ticks']; step=env.steps
        cash=s['cash']; debt=s['bank_loan']; guests=s['guests']; rating=s['rating']
        cap=s.get('suggested_guest_maximum') or 0
        month=s['date']['monthsElapsed']; final_season=month>=27
        rides=s['rides']; byid={r['ride_id']:r for r in rides}
        amusement=[r for r in rides if r['classification']=='ride']
        open_rides=[r for r in amusement if r['status']=='open']
        staff=Counter(x['staff_type'] for x in s['finance']['staff'])
        maintenance=s['finance']['maintenance_rides']
        happiness=s.get('guest_happiness',{}).get('mean_happiness')
        demand=getattr(env,'_recent_ride_customers',{})
        # Smooth the noisy per-step customer observations with a short window.
        self.history.append((tick,cash,guests,rating,cap))
        self.history=self.history[-32:]
        for rid in byid:
            self.customers[rid]=.8*self.customers[rid]+.2*demand.get(rid,0)
            self.price_age[rid]+=1
        for rid in list(self.customers):
            if rid not in byid: self.customers.pop(rid,None); self.price_age.pop(rid,None)
        legal=[(i,a) for i,a in enumerate(env._resolved_specs) if mask[i]]
        def available(a,cooldown): return tick-self.last.get(self.key(a),-10**9)>=cooldown
        def select(candidates,reason):
            if candidates:
                self.why=reason; return candidates[0][0]
            return None
        def pick(kind,reason,condition=lambda a:True,cooldown=0,sort=None):
            items=[(i,a) for i,a in legal if a.kind==kind and condition(a) and available(a,cooldown)]
            if sort is not None: items.sort(key=lambda row:sort(row[1]))
            return select(items,reason)
        def price(a):
            values=byid.get(a.args.get('ride_id'),{}).get('prices_raw') or []
            slot=a.args.get('item_slot',0)
            return values[slot] if slot<len(values) and isinstance(values[slot],int) else None
        def name_contains(r,words): return any(x in r.get('name','').lower() for x in words)
        def service_count(words): return sum(name_contains(r,words) and r['status']=='open' for r in rides if r['classification']!='ride')
        def service_missing():
            scale=max(1,ceil(guests/350))
            groups=[(('drink','beverage'),('build_drinks_stall',),scale),
                    (('toilet','restroom','bathroom','lavatory'),('build_restroom',),scale),
                    (('burger','doughnut','donut','food','pizza','fries','hot dog','ice cream','chicken','sandwich'),('build_burger_bar','build_donut_shop'),scale)]
            return [names for words,names,target in groups if service_count(words)<target]
        missing=service_missing()
        # Spend on operations first. Do not select demolition, firing or closure.
        staff_goals={'mechanic':max(1,ceil(len(amusement)/6)),
                     'handyman':max(2,ceil(guests/120))}
        if cash>=2000:
            for typ,goal in staff_goals.items():
                if staff[typ]<goal:
                    i=pick('staff_hire','essential '+typ,lambda a:a.args.get('staff_type')==typ,cooldown=1024)
                    if i is not None:return i
        # Preserve the whole starting park; reopen closed attractions and services.
        for kind in ('ride_status','shop_status','facility_status'):
            i=pick(kind,'reopen existing attraction',lambda a:a.args.get('status')=='open',cooldown=8192)
            if i is not None:return i
        i=pick('staff_orders','mechanics inspect and fix',lambda a:a.args.get('staff_type')=='mechanic' and a.args.get('orders')==3,cooldown=4096)
        if i is not None:return i
        # Fix existing service/reliability problems rather than selling assets.
        i=pick('ride_inspection','short inspection interval',lambda a:a.args.get('interval')==0 and (
            (maintenance.get(str(a.args.get('ride_id')),{}).get('downtime') or 0)>5 or
            (maintenance.get(str(a.args.get('ride_id')),{}).get('reliability') or 100)<70),cooldown=8192)
        if i is not None:return i
        # Retain some research early to unlock a more diverse construction catalog.
        if month>=12 or (cash<5000 and debt>=180000):
            i=pick('research_funding','cut discretionary research',lambda a:a.args.get('funding')==0,cooldown=16384)
            if i is not None:return i
        elif month<12 and cash>=10000:
            i=pick('research_funding','normal research to unlock rides',lambda a:a.args.get('funding')==2 and (s.get('research') or {}).get('funding',2) in (0,1),cooldown=32768)
            if i is not None:return i
        # A funded, measured build campaign; debt is capital, not an unlimited bailout.
        high_growth=self.profile=='growth'
        loan_limit=min(s.get('max_bank_loan') or 350000, (300000 if high_growth else 220000))
        reserve=10000 if high_growth else 16000
        # Target the native suggested maximum; capacity is not a hard guest ceiling.
        target_cap=min(1650,max(300+month*45, guests+120)) if high_growth else min(1650,max(300,guests+120),300+month*45)
        capacity_gap=cap<target_cap and month<30
        can_build_ride=any(a.kind=='flat_ride_build' for _,a in legal)
        if (cash<reserve+7000 and debt+10000<=loan_limit and rating>=500 and month<29
                and ((capacity_gap and can_build_ride) or bool(missing) or any(staff[t]<n for t,n in staff_goals.items()))):
            i=pick('loan_borrow','capital for operations and capacity',cooldown=1024)
            if i is not None:return i
        # Maintain an emergency reserve only for genuine recovery, capped by policy.
        if cash<3000 and debt+10000<=loan_limit and rating>=300 and guests>=50:
            i=pick('loan_borrow','limited emergency liquidity',cooldown=4096)
            if i is not None:return i
        if cash>=reserve and step-self.last_build_step>=2:
            for group in missing:
                i=pick('stall_build','fill essential guest-service gap',lambda a:a.name in group,cooldown=4096)
                if i is not None:return i
        # Price based on actual patronage, not indefinite increases/decreases.
        # Existing prices are in raw native units. Never target prices outside catalog bounds.
        if step>=12 and step%3==0:
            def raise_ok(a):
                p=price(a); rid=a.args.get('ride_id'); r=byid.get(rid,{})
                if p is None or a.args.get('delta_raw',0)<=0:return False
                limit=55 if name_contains(r,('coaster','microfobia','wild mouse')) else 30
                return p<limit and self.customers[rid]>=2 and rating>=650
            def lower_ok(a):
                p=price(a); rid=a.args.get('ride_id'); r=byid.get(rid,{})
                if p is None or a.args.get('delta_raw',0)>=0:return False
                floor=15 if name_contains(r,('coaster','microfobia','wild mouse')) else 8
                return p>floor and self.price_age[rid]>=8 and self.customers[rid]<.6 and (rating<750 or guests>100)
            i=pick('ride_price_delta','demand-supported price increase',raise_ok,cooldown=8192)
            if i is not None:return i
            i=pick('ride_price_delta','reduce poorly patronized ride price',lower_ok,cooldown=8192)
            if i is not None:return i
        if (cash>=reserve+10000 and rating>=700 and cap>=350 and guests<.70*cap
                and len(open_rides)>=3):
            i=pick('marketing_park','attract guests to underused existing capacity',cooldown=16384)
            if i is not None:return i
        # Avoid constructing all of one kind. Build verified open flat rides only.
        if capacity_gap and cash>=reserve+5000 and rating>=600 and step-self.last_build_step>=3:
            preference={'TOP_SPIN':0,'_3D_CINEMA':1,'TWIST':2,'SPACE_RINGS':3,'HAUNTED_HOUSE':4,'CROOKED_HOUSE':5,'MERRY_GO_ROUND':6}
            def order(a):
                obj=a.args.get('object_path',''); return (self.built[obj],preference.get(obj.split('.')[-1],9),a.name)
            i=pick('flat_ride_build','expand native guest capacity',cooldown=4096,sort=order)
            if i is not None:return i
            # If spatial slots vanish, extend the public path rather than delete rides.
            if not can_build_ride:
                i=pick('path_line','extend connected network when no build is legal',cooldown=8192)
                if i is not None:return i
        # Marketing duration is two in-game weeks (~8192 ticks); never spam it.
        if (cash>=reserve+7000 and rating>=600 and len(open_rides)>=2 and
                ((guests<min(1500,cap+100) and cap>=250) or final_season)):
            i=pick('marketing_park','fund guest acquisition campaign',cooldown=8192)
            if i is not None:return i
        if self.profile=='balanced' and cash>=40000 and debt>100000 and not capacity_gap:
            i=pick('loan_repay','repay surplus capital',cooldown=8192)
            if i is not None:return i
        self.why='observe park response / no justified legal action'
        return 0
