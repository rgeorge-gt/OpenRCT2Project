from rewards.objectives import CRAZY_CASTLE, ParkMetrics, calculate_reward, goal_status

def test_crazy_castle_guest_progress():
    s=goal_status(CRAZY_CASTLE, ParkMetrics(cash_raw=7225, guests=132, rating=817))
    assert abs(s['progress']-0.088)<1e-9
    assert s['missing_guests']==1368
    assert s['criteria_met_now'] is False

def test_happiness_telemetry_not_assumed_when_disabled():
    x=ParkMetrics(cash_raw=1000, guests=130, rating=800)
    y=ParkMetrics(cash_raw=900, guests=140, rating=801)
    r, details=calculate_reward(x,y,CRAZY_CASTLE)
    assert isinstance(r,float)
    assert details['components']['guest_happiness']==0
