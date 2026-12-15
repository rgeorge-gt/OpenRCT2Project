from bridge.telemetry import guest_summary

def test_only_in_park_guests_counted():
    v=guest_summary([{'isInPark':True,'happiness':200},
                     {'isInPark':False,'happiness':0},
                     {'isInPark':True,'happiness':100}])
    assert v['sample_size']==2
    assert v['all_entity_count']==3
    assert v['mean_happiness']==150
    assert v['unhappy_fraction']==0.5

def test_empty_park_does_not_divide_by_zero():
    v=guest_summary([])
    assert v['mean_happiness'] is None
