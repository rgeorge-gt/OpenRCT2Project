"""Offline dispatch tests for added native management operations."""
from pathlib import Path
from gameplay.catalog import ActionSpec, read_catalog
from gameplay.controller import legal_mask, dispatch


class Game:
    def __init__(self):
        self.calls=[]
        self.prices={0:[15], 4:[20], 5:[10], 9:[12, 15]}
        self.status={0:'open',4:'open',5:'open',9:'open'}
        self.entrance_fee=0

    def execute(self, endpoint, params=None):
        self.calls.append((endpoint, params))
        if endpoint=='get_version':
            return {'success':True,'payload':{'pluginVersion':'1.8.0','apiVersion':124}}
        if endpoint=='park.cash':return {'success':True,'payload':7000}
        if endpoint=='park.entranceFee':return {'success':True,'payload':self.entrance_fee}
        if endpoint=='rides':
            idx=params['id']
            if idx not in self.prices: return {'success':False}
            return {'success':True,'payload':{'id':idx,'classification':'stall' if idx==9 else 'ride',
                'status':self.status[idx], 'price':self.prices[idx], 'name':str(idx)}}
        if endpoint=='ridesetprice':
            self.prices[params['ride']][0 if params['isPrimaryPrice'] else 1]=params['price']
        if endpoint=='ridesetstatus':
            self.status[params['ride']]={0:'closed',1:'open',2:'testing'}[params['status']]
        if endpoint=='parksetentrancefee': self.entrance_fee=params['value']
        return {'success':True,'payload':{}}


def finance():
    return {'entrance_fee_allowed':False,
            'staff':[{'id':2,'staff_type':'handyman','orders':0},
                     {'id':9,'staff_type':'handyman','orders':0},
                     {'id':15,'staff_type':'mechanic','orders':3}],
            'maintenance_rides':{'0':{'inspection_interval':1,'reliability':45}}}


def test_shop_pricing_dispatch_verifies_slot_and_rides():
    game=Game()
    spec=ActionSpec('shop','shop_price_delta',{'ride_id':9,'item_slot':1,'delta_raw':2})
    assert legal_mask(game,[ActionSpec('wait','wait'), spec])[1]
    assert dispatch(game,spec)['price_raw']==17
    assert game.prices[9][1]==17


def test_entrance_fee_masked_where_scenario_disallows():
    game=Game()
    spec=ActionSpec('fee','entrance_fee_delta',{'delta_raw':1})
    assert legal_mask(game,[ActionSpec('wait','wait'),spec],snapshot=finance())==[True,False]


def test_fire_staff_respects_reserve_and_uses_native_id():
    game=Game()
    spec=ActionSpec('fire','staff_fire',{'staff_type':'handyman','min_remaining':1})
    assert legal_mask(game,[ActionSpec('wait','wait'),spec],finance())[1]
    result=dispatch(game,spec,finance())
    assert result['staff_id']==9
    assert ('stafffire',{'id':9}) in game.calls


def test_ride_status_and_inspection_use_native_actions():
    game=Game()
    test=ActionSpec('close','ride_status',{'ride_id':0,'status':'closed'})
    dispatch(game,test)
    assert game.status[0]=='closed'
    testing=ActionSpec('test','ride_status',{'ride_id':0,'status':'testing'})
    dispatch(game,testing)
    inspect=ActionSpec('inspect','ride_inspection',{'ride_id':0,'interval':0})
    assert legal_mask(game,[ActionSpec('wait','wait'),inspect],finance())[1]
    dispatch(game,inspect)
    assert ('ridesetsetting',{'ride':0,'setting':5,'value':0}) in game.calls


def test_new_catalogs_are_parseable_and_without_construction():
    root=Path(__file__).resolve().parents[1]
    economic=read_catalog(root/'config/actions_economic_2_month.json')
    validation=read_catalog(root/'config/actions_economic_validation.json')
    four_year=read_catalog(root/'config/actions_scenario_4y.json')
    required={'staff_fire','shop_price_delta','entrance_fee_delta',
              'ride_status','ride_inspection','ride_refurbish','staff_orders'}
    assert required.issubset({s.kind for s in economic})
    assert not any(a.enabled and a.kind in required for a in economic)
    assert required.issubset({s.kind for s in validation if s.enabled})
    assert not any(a.kind in ('path_line','flat_ride_build','stall_build') for a in economic)
    assert len(four_year)>=2


def test_closed_stall_can_be_opened_then_priced():
    game=Game()
    game.status[9]='closed'
    actions=[ActionSpec('wait','wait'),
             ActionSpec('open_stall','shop_status',{'ride_id':9,'status':'open'}),
             ActionSpec('price','shop_price_delta',{'ride_id':9,'delta_raw':1})]
    assert legal_mask(game,actions)==[True, True, False]
    result=dispatch(game,actions[1])
    assert result['status']=='open'
    assert legal_mask(game,actions)==[True,False,True]
    assert dispatch(game,actions[2])['price_raw']==13


def test_staff_orders_are_masked_when_target_already_has_orders():
    game=Game()
    same=ActionSpec('same','staff_orders',{'staff_type':'mechanic','orders':3})
    change=ActionSpec('change','staff_orders',{'staff_type':'mechanic','orders':1})
    assert legal_mask(game,[ActionSpec('wait','wait'),same,change],finance())==[True,False,True]
    result=dispatch(game,change,finance())
    assert result['success']
    assert ('staffsetorders',{'id':15,'staffOrders':1}) in game.calls


def test_disabled_economic_actions_never_enter_rl_mask():
    root=Path(__file__).resolve().parents[1]
    specs=read_catalog(root/'config/actions_economic_2_month.json')
    assert not any(s.kind == 'shop_status' and s.enabled for s in specs)
    assert not any(s.kind == 'entrance_fee_delta' and s.enabled for s in specs)
