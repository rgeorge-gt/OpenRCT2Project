"""v0.9.0 strategic controller: read-only diagnosis, legal 92-template actions.
Strategic constraints are policy choices, not native legality. All outcomes native.
"""
from collections import Counter, defaultdict, deque
from math import ceil
import math

DIAGNOSTICS=('hungry','thirsty','toilet','nauseated','tired','low_cash','lost','leaving','cleanliness','vandalism','crowding','ride_price','shop_price','queue','need_food','need_drink','need_toilet','navigation','thrill')
MODES=('auto','maintenance','services','finance','growth','marketing','infrastructure')


def diagnostics(s):
    h=s['guest_happiness']; d=h.get('diagnostics')
    if not isinstance(d,dict) or d.get('version')!=1 or d.get('sample_size')!=h.get('sample_size'):
        raise RuntimeError('Guest-aware telemetry missing/stale. Reinstall v0.9.0 integrated plugin and close OpenRCT2 before retrying.')
    rates=d.get('rates',{})
    for k in DIAGNOSTICS:
        v=rates.get(k)
        if type(v) not in (float,int) or not math.isfinite(v) or not 0<=v<=1:
            raise RuntimeError(f'Invalid guest diagnostic {k}: {v!r}')
    for k in ('mean_cash_raw','mean_happiness_target'):
        v=d.get(k)
        if d['sample_size'] and (type(v) not in (float,int) or not math.isfinite(v)):
            raise RuntimeError(f'Invalid guest diagnostic {k}: {v!r}')
    return d


def service_group(r):
    name=str(r.get('name','')).lower()
    if r.get('classification')=='ride': return None
    if any(x in name for x in ('drink','lemonade','coffee','tea','beverage','chocolate')):return 'drink'
    if any(x in name for x in ('toilet','restroom','bathroom','lavatory')):return 'toilet'
    if any(x in name for x in ('burger','doughnut','donut','food','pizza','fries','hot dog','ice cream','chicken','sandwich','chips','noodle','popcorn')):return 'food'
    if any(x in name for x in ('information','kiosk')):return 'info'
    return None


def shape_reward(before,after,base,ticks):
    """Keep v3 finance/native reward; add time-scaled survival/progress terms.
    No positive reward for merely building, selling, borrowing or lowering population.
    """
    d=diagnostics(after)['rates']; elapsed=max(0,ticks)/16384
    # Schedule calibrated as a proposal, not the official game's milestones.
    t=min(1., max(0.,(after['date']['monthsElapsed']+after['date']['monthProgress']/65536-1)/31))
    guest_target=132+(1500-132)*t
    rides=sum(r['classification']=='ride' and r['status']=='open' for r in after['rides'])
    distress=max(d['hungry'],d['thirsty'],d['toilet'],d['cleanliness'],d['navigation'],d['lost'],d['leaving'])
    c={'rating_buffer_time':-24*max(0,800-after['rating'])/800*elapsed,
       'attendance_schedule_time':-12*max(0,guest_target-after['guests'])/1500*elapsed,
       'essential_distress_time':-18*distress*elapsed,
       'functional_ride_shortfall_time':-20*max(0,3-rides)/3*elapsed}
    return float(base+sum(c.values())),c


class GuestAwareController:
    def __init__(self):
        self.last={};self.history=deque(maxlen=16);self.customers=defaultdict(float);self.built=Counter();self.last_build=-100;self.last_error={};self.last_action='';self.why='';self.mode='auto';self._prepared=-1;self._candidates=[]

    def key(self,a):
        if a.kind in ('ride_price_delta','shop_price_delta'):return ('price',a.args.get('ride_id'),a.args.get('item_slot',0))
        if a.kind in ('flat_ride_build','stall_build'):return ('build',a.args.get('object_path'))
        if a.kind=='path_amenity':return ('amenity',a.args.get('amenity'))
        if a.kind in ('path_line','path_expand','path_reroute','path_remove'):return ('path',)
        return (a.kind,a.args.get('ride_id'),a.args.get('staff_type'),a.args.get('status'),a.args.get('interval'))

    def record(self,a,info,s):
        self.last[self.key(a)]=s['ticks'];self.last_action=a.name
        if info.get('action_error'):self.last_error[a.name]=s['ticks']
        if a.kind in ('flat_ride_build','stall_build'):
            self.last_build=info['total_steps']
            if info.get('action_executed') and not info.get('action_error'):self.built[a.args.get('object_path')]+=1
        self._prepared=-1

    def candidates(self,env):
        if self._prepared==env.steps:return self._candidates
        s=env.last_snapshot; d=diagnostics(s); r=d['rates']; now=s['ticks']; guests=s['guests']; rating=s['rating']; cash=s['cash']; loan=s['bank_loan']; cap=s.get('suggested_guest_maximum') or 0; month=s['date']['monthsElapsed']; step=env.steps
        staff=Counter(x['staff_type'] for x in s['finance']['staff']); rides=s['rides']; byid={x['ride_id']:x for x in rides}; amusement=[x for x in rides if x['classification']=='ride']; opened=sum(x['status']=='open' for x in amusement)
        services=Counter(service_group(x) for x in rides if x['status']=='open' and x['classification']!='ride'); maintenance=s['finance']['maintenance_rides']; complaints=d['ride_price_complaints']
        self.history.append((now,s['finance']['operating_total_raw'],rating,guests)); span=max(1,now-self.history[0][0]); rate=(s['finance']['operating_total_raw']-self.history[0][1])*16384/span if len(self.history)>1 else 0
        for rid in byid:self.customers[rid]=.75*self.customers[rid]+.25*getattr(env,'_recent_ride_customers',{}).get(rid,0)
        food=max(r['hungry'],r['need_food']);drink=max(r['thirsty'],r['need_drink']);toilet=max(r['toilet'],r['need_toilet']); clean=r['cleanliness']; nav=max(r['navigation'],r['lost'],r['crowding']);price=r['ride_price'];shop_price=r['shop_price']
        critical=rating<700 or max(food,drink,toilet,clean,nav,r['leaving'])>.25
        # Proactive cleaning with explicit native sweep/bin orders, and workload-based staffing.
        goals={'handyman':min(12,max(2,ceil(guests/105),ceil(guests/65) if clean>.10 else 0)),
               'mechanic':min(8,max(1,ceil(len(amusement)/4))),
               'security':min(4,max(1 if guests>=250 else 0,ceil(guests/450) if r['vandalism']>.02 else 0)),
               'entertainer':min(4,ceil(guests/350)) if rating<730 and (r['queue']>.05 or r['leaving']>.08) else 0}
        need={'food':food,'drink':drink,'toilet':toilet,'info':nav}; targets={'food':max(1,ceil(guests/220)),'drink':max(1,ceil(guests/220)),'toilet':max(1,ceil(guests/300)),'info':1}
        needbuild=any(services[k]<targets[k] for k in targets) or any(need[k]>.15 and services[k]<max(targets[k]+1,ceil(guests/140)) for k in ('food','drink','toilet'))
        growth_allowed=rating>=755 and max(food,drink,toilet,clean,nav,r['leaving'])<.18 and month<30 and opened>=3
        gap=cap<min(1700,max(350,guests+180,300+month*43))
        # Capital is capped, lower while rating is poor; emergency borrowing is for essentials only.
        loan_cap=min(s.get('max_bank_loan') or 300000,280000 if growth_allowed else 240000)
        reserve=max(5000,min(15000,int(max(0,-rate)*.5)))
        can_invest=cash>=reserve+3000 and (rate>=-22000 or month<6 or cash>=30000)
        mask=env.get_action_mask(); candidates=[]
        def offer(i,a,mode,score,reason,cooldown=0):
            if score<=0 or now-self.last.get(self.key(a),-10**9)<cooldown or now-self.last_error.get(a.name,-10**9)<8192:return
            candidates.append((float(score),i,mode,reason))
        for i,a in enumerate(env._resolved_specs):
            if not mask[i] or i==0:continue
            k=a.kind;p=a.args;rid=p.get('ride_id');ride=byid.get(rid,{});md=maintenance.get(str(rid),{});rel=md.get('reliability');down=md.get('downtime') or 0;demand=self.customers[rid] if rid is not None else 0
            if k=='staff_hire':
                typ=p.get('staff_type'); deficit=goals.get(typ,0)-staff[typ]
                if deficit>0 and cash>=2000:
                    boost=20*clean if typ=='handyman' else 30*r['vandalism'] if typ=='security' else 0
                    offer(i,a,'maintenance' if typ in ('mechanic','handyman') else 'services',90+boost+min(10,deficit*2),f'cover {typ} workload',1024)
            elif k=='staff_orders' and p.get('orders')==3:
                offer(i,a,'maintenance',95,'restore inspection and repair orders',2048)
            elif k=='ride_refurbish' and cash>=reserve+5000:
                offer(i,a,'maintenance',82,'renew closed unreliable ride',16384)
            elif k=='ride_status' and p.get('status')=='closed' and rel is not None and rel<35 and down>25 and opened>=5 and cap>guests+100 and cash>=reserve+5000:
                offer(i,a,'maintenance',73,'temporarily close unreliable surplus ride for refurbishment',16384)
            elif k in ('ride_status','shop_status','facility_status') and p.get('status')=='open':
                if ride and (rel is None or rel>=40 or k!='ride_status'):offer(i,a,'maintenance' if k=='ride_status' else 'services',86,'reopen existing attraction or service',8192)
            elif k=='ride_inspection' and p.get('interval')==0 and (down>2 or (rel is not None and rel<80)):
                offer(i,a,'maintenance',70+min(20,down),'shorten inspections on unreliable ride',8192)
            elif k=='stall_build' and cash>=max(3000,reserve-2000) and step-self.last_build>=2:
                obj=p.get('object_path','').lower(); group='drink' if 'drink' in obj else 'toilet' if 'restroom' in obj else 'info' if 'information' in obj else 'food' if any(x in obj for x in ('burger','donut','doughnut')) else None
                if group and (services[group]<targets[group] or (need[group]>.15 and services[group]<max(targets[group]+1,ceil(guests/140)))):
                    score=75+110*need[group]+(15 if services[group]==0 else 0)
                    offer(i,a,'services',score,f'{group} capacity / measured guest need',4096)
            elif k=='path_amenity' and cash>=3000:
                kind=p.get('amenity'); pressure=clean if kind=='bin' else r['tired'] if kind=='bench' else 0
                if pressure>.04 or (kind=='bin' and guests>=150 and not any(key==('amenity','bin') for key in self.last)):
                    offer(i,a,'infrastructure',62+100*pressure,f'place {kind} near complaint hotspot',4096)
            elif k in ('path_expand','path_line','path_reroute') and cash>=reserve:
                if nav>.07 and k!='path_line':offer(i,a,'infrastructure',64+100*nav,'address navigation/crowding near candidate hotspot',8192)
                elif growth_allowed and gap and k=='path_line' and not any(mask[j] and b.kind=='flat_ride_build' for j,b in enumerate(env._resolved_specs)):
                    offer(i,a,'growth',57,'create connected development site',8192)
            elif k in ('ride_price_delta','shop_price_delta'):
                prices=ride.get('prices_raw') or [];slot=p.get('item_slot',0); v=prices[slot] if len(prices)>slot else None
                if not isinstance(v,(int,float)):continue
                isride=k=='ride_price_delta'; complain=complaints.get(str(rid),0)/max(1,guests) if isride else shop_price
                if p['delta_raw']<0 and v>2 and (complain>.015 or (isride and price>.10 and v>15) or (not isride and shop_price>.04 and v>10)):
                    offer(i,a,'finance',72+150*complain,'reduce price with complaint evidence',8192)
                elif p['delta_raw']>0 and complain<.015 and r['low_cash']<.35:
                    limit=(45 if 'microfobia' in ride.get('name','').lower() or 'coaster' in ride.get('name','').lower() else 26) if isride else 18
                    floor=12 if isride else 8
                    if v<limit and (v<floor or demand>=3) and (price<.10 if isride else shop_price<.05):
                        offer(i,a,'finance',55+min(20,demand)+(14 if v<floor else 0)+(10 if rate<0 else 0),'raise underpriced or well-used attraction within cap',8192)
            elif k=='research_funding' and p.get('funding')==0 and (rate<0 or cash<10000):
                offer(i,a,'finance',79,'reduce recurring research expenditure',16384)
            elif k=='loan_borrow' and loan+p['amount']<=loan_cap and month<29:
                # No borrowing for speculative construction below rating floor.
                needstaff=any(staff[t]<n for t,n in goals.items()); operational=(needbuild or needstaff or clean>.12 or nav>.12)
                if cash<reserve+2000 and (operational or (growth_allowed and gap and rate>=-22000)) and (rating>=550 or (operational and guests>=100 and loan<220000)):
                    offer(i,a,'finance',83 if operational else 66,'limited essential service or capacity investment capital',2048)
            elif k=='loan_repay' and cash>=max(30000,reserve+20000) and loan>100000 and rate>=0 and not needbuild:
                offer(i,a,'finance',76,'repay debt from operating surplus',8192)
            elif k=='flat_ride_build' and growth_allowed and gap and can_invest and not needbuild and step-self.last_build>=3:
                variety=self.built[p.get('object_path')]; offer(i,a,'growth',68-min(20,4*variety)+min(12,12*r['thrill']+12*r['queue']), 'expand capacity with healthy rating and services',4096)
            elif k=='marketing_park' and growth_allowed and cash>=reserve+7000 and guests<min(1500,cap*1.05) and cap>=250 and rate>=-12000:
                offer(i,a,'marketing',63+(8 if month>=25 else 0),'market healthy capacity',16384)
            elif k=='staff_fire' and rating>=780 and rate<0 and cash<5000:
                typ=p.get('staff_type');
                if staff[typ]>goals.get(typ,0)+1:offer(i,a,'finance',44,'remove genuinely excess staffing',16384)
            elif k in ('ride_demolish','shop_demolish') and rating>=780 and rate<0 and cash<3000 and ride.get('status')=='closed' and (ride.get('total_profit_raw') or 0)<-1000:
                # Existing catalog remains available; only surplus, closed, loss-making nonessential assets.
                if (k=='ride_demolish' and opened>=5 and cap>guests+200) or (k=='shop_demolish' and service_group(ride) is None and len(rides)>8):offer(i,a,'finance',45,'dispose of surplus closed loss-making asset',32768)
        # When rating/needs are critical, never choose discretionary growth or marketing.
        if critical:candidates=[x for x in candidates if x[2] not in ('growth','marketing')]
        candidates.sort(key=lambda x:(-x[0],x[1]));self._prepared=step;self._candidates=candidates
        return candidates

    def available_modes(self,env):
        candidates=self.candidates(env);groups={x[2] for x in candidates}
        return [True]+[m in groups for m in MODES[1:]]

    def teacher_mode(self,env):
        c=self.candidates(env);return MODES.index(c[0][2]) if c else 0

    def choose(self,env,mode=0):
        c=self.candidates(env); requested=MODES[mode];self.mode=requested
        if c:
            # Essential staffing or immediate service crisis takes precedence over optional growth.
            # Same guard for teacher and learned policy; record actual override.
            top=c[0]; eligible=[x for x in c if x[2]==requested]
            selected=top if requested=='auto' or not eligible or top[0]>=100 else eligible[0]
            self.mode=selected[2];self.why=selected[3];return selected[1]
        self.mode='auto';self.why='no justified legal action; observe response';return 0
