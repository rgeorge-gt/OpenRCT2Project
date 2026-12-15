"""Magnitude-based native scenario reward; only engine status determines victory."""
from bridge.finance import operating_change

WEIGHTS = {'guest_growth': 150., 'rating_deficit': 25., 'happiness': 10.,
           'debt_adjusted_cash': 4., 'operating_profit': 8., 'solvency': 10.,
           'rating_shortfall_time': 12., 'native_victory': 250., 'native_failure': -250.}

def integrated_reward(before, after, ticks):
    w=WEIGHTS
    financial=operating_change(before['finance'],after['finance'])
    debt=lambda s:s['cash']-s['bank_loan']
    deficit=lambda s:max(0,600-s['rating'])/600
    h0=before['guest_happiness']['mean_happiness']; h1=after['guest_happiness']['mean_happiness']
    # Net changes telescope; a tiny gain and large loss cannot cancel by sign.
    c={'guest_growth':w['guest_growth']*(after['guests']-before['guests'])/1500,
       'rating_deficit':w['rating_deficit']*(deficit(before)-deficit(after)),
       'happiness':w['happiness']*(h1-h0)/255 if h0 is not None and h1 is not None else 0.,
       'debt_adjusted_cash':w['debt_adjusted_cash']*(debt(after)-debt(before))/100000,
       'operating_profit':w['operating_profit']*financial['operating_profit_raw']/100000,
       'solvency':-w['solvency']*max(0,-after['cash'])/100000*ticks/16384,
       'rating_shortfall_time':-w['rating_shortfall_time']*deficit(after)*ticks/16384,
       'native_victory':w['native_victory'] if after['scenario_status']=='completed' else 0.,
       'native_failure':w['native_failure'] if after['scenario_status']=='failed' else 0.}
    return sum(c.values()), {**financial,'components':c,'operating_profit_rate_raw_per_1024_ticks':financial['operating_profit_raw']*1024/max(1,ticks)}

# Raw monetary scale is explicit; time penalties scale by elapsed native ticks.
V2_WEIGHTS={'guest_growth':200.,'rating_change':35.,'rating_deficit':35.,'happiness':15.,
            'debt_adjusted_cash':12.,'operating_profit':12.,'cash_reserve':8.,
            'solvency':18.,'rating_shortfall_time':20.,'capacity':25.,'downtime':8.,
            'native_victory':1000.,'native_failure':-1000.}

def integrated_reward_v2(before, after, ticks):
    w=V2_WEIGHTS
    financial=operating_change(before['finance'],after['finance'])
    debt=lambda s:s['cash']-s['bank_loan']
    deficit=lambda s:max(0,600-s['rating'])/600
    # Capacity is a native guest-capacity proxy, not a build-count bonus.
    capacity=lambda s: min(1500,max(0,s.get('suggested_guest_maximum') or 0))/1500
    downtime=lambda s: sum((r.get('downtime') or 0) for r in s['finance']['maintenance_rides'].values())/max(1,len(s['finance']['maintenance_rides']))/100
    h0=before['guest_happiness']['mean_happiness'];h1=after['guest_happiness']['mean_happiness']
    months=max(0,ticks)/16384
    terminal=before['scenario_status'] not in ('completed','failed')
    c={'guest_growth':w['guest_growth']*(after['guests']-before['guests'])/1500,
       'rating_change':w['rating_change']*(after['rating']-before['rating'])/1000,
       'rating_deficit':w['rating_deficit']*(deficit(before)-deficit(after)),
       'happiness':w['happiness']*(h1-h0)/255 if h0 is not None and h1 is not None else 0.,
       'debt_adjusted_cash':w['debt_adjusted_cash']*(debt(after)-debt(before))/100000,
       'operating_profit':w['operating_profit']*financial['operating_profit_raw']/100000,
       'cash_reserve':-w['cash_reserve']*min(1,max(0,10000-after['cash'])/10000)*months,
       'solvency':-w['solvency']*max(0,-after['cash'])/100000*months,
       'rating_shortfall_time':-w['rating_shortfall_time']*deficit(after)*months,
       'capacity':w['capacity']*(capacity(after)-capacity(before)),
       'downtime':-w['downtime']*downtime(after)*months,
       'native_victory':w['native_victory'] if terminal and after['scenario_status']=='completed' else 0.,
       'native_failure':w['native_failure'] if terminal and after['scenario_status']=='failed' else 0.}
    return float(sum(c.values())),{**financial,'components':c,'operating_profit_rate_raw_per_1024_ticks':financial['operating_profit_raw']*1024/max(1,ticks)}
