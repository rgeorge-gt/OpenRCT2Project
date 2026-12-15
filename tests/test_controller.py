import pytest
from gameplay.catalog import ActionSpec
from gameplay.controller import legal_mask, dispatch

class FakeGame:
    def execute(self,endpoint,params=None):
        if endpoint=='rides':
            assert params is not None and 'id' in params, 'Bulk rides request is forbidden'
            if params['id'] == 0:
                return {'success':True,'payload':{'id':0,'status':'open','price':[15]}}
            return {'success':False,'error':'not_found'}
        if endpoint=='park.cash':return {'success':True,'payload':7225}
        if endpoint=='park':return {'success':True,'payload':{'bankLoan':1000}}
        if endpoint=='get_version':return {'success':True,'payload':{'pluginName':'openrct2-bridge',
            'pluginVersion':'1.8.0','apiVersion':124}}
        return {'success':True,'payload':{}}

def test_legal_mask_respects_disabled_and_ride_presence():
    specs=[ActionSpec('wait','wait'),
           ActionSpec('absent','ride_price_delta',{'ride_id':5,'delta_raw':1}),
           ActionSpec('disabled','staff_hire',{'staff_type':'handyman'},False)]
    assert legal_mask(FakeGame(),specs)==[True,False,False]

def test_wait_does_not_mutate_game():
    assert dispatch(FakeGame(),ActionSpec('wait','wait'))['executed'] is False

def test_invalid_status_rejected():
    with pytest.raises(ValueError,match='Only open'):
        dispatch(FakeGame(), ActionSpec('broken','ride_status',{'ride_id':0,'status':'simulating'}))
