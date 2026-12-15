"""Regression tests for the Dec 14 integrated JSON failure, without OpenRCT2."""
import io
import json
import pytest
from bridge import compact_rides as cr
from bridge.finance import parse_export
from bridge.ride_index import read_ride, known_ride_ids
from bridge.observations import get_ride_observations
from gameplay.controller import legal_mask
from gameplay.catalog import ActionSpec
from test_finance import export_value


def row(rid=0, cls='ride'):
    return dict(id=rid, name='Café ride',type=1, classification=cls,status='open',
                price=[15,0], stations=[], totalCustomers=8,totalProfit=88,
                inspection_interval=2,reliability=80,downtime=0)


READER=dict(protocol=1,port=20142,session='test-session')


class Game:
    def execute(self,endpoint,params=None):
        assert endpoint != 'rides', 'Full ride serialization must not be used'
        if endpoint=='park.cash': return {'success':True,'payload':10000}
        raise AssertionError(endpoint)


def test_integrated_snapshot_and_mask_never_query_full_ride():
    game=Game(); rows={0:row(), 900:row(900,'stall')}
    cr.register_reader(game,READER,rows)
    assert known_ride_ids(game)==(0,900)
    obs=get_ride_observations(game,compact_rides=rows)
    assert [r['ride_id'] for r in obs]==[0,900]
    specs=[ActionSpec('wait','wait'),ActionSpec('price','ride_price_delta',{'ride_id':0,'delta_raw':1}),
           ActionSpec('shop','shop_price_delta',{'ride_id':900,'delta_raw':1,'item_slot':0}),
           ActionSpec('demolish','ride_demolish',{'ride_id':0}),
           ActionSpec('demolish_shop','shop_demolish',{'ride_id':900,'classification':'stall'})]
    assert legal_mask(game,specs,{'compact_rides':rows},planned=True)==[True]*5
    cr.register_reader(game,READER,{900:rows[900]})
    assert known_ride_ids(game)==(900,)


def test_integrated_export_requires_new_plugin_and_valid_ids():
    data=export_value(); value=data['openrct2.rl_economic_telemetry.v1']
    with pytest.raises(cr.RideReadError,match='reinstall'):
        parse_export(data,256,require_compact_rides=True)
    value.update(ride_reader=READER,rides={'900':row(900)})
    assert parse_export(data,256,require_compact_rides=True)['compact_rides'][900]==row(900)
    value['rides']['900']=row(901)
    with pytest.raises(cr.RideReadError,match='Invalid compact'):
        parse_export(data,256,require_compact_rides=True)


class Sock:
    def __init__(self,frame): self.frame=frame
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def settimeout(self,n): pass
    def sendall(self,payload): self.request=json.loads(payload)
    def makefile(self,mode): return io.BytesIO(self.frame)


def test_fresh_live_lookup_and_confirmed_absence(monkeypatch):
    game=Game();cr.register_reader(game,READER,{0:row()})
    reply=dict(session=READER['session'],id=0,ok=True,ride=row())
    def connect(address,timeout):
        assert address==('127.0.0.1',20142)
        return Sock(json.dumps(reply).encode()+b'\n')
    monkeypatch.setattr(cr.socket,'create_connection',connect)
    assert read_ride(game,0)==row()
    reply['ride']=None
    assert read_ride(game,0) is None
    reply['ok']=False
    with pytest.raises(cr.RideReadError): read_ride(game,0)


@pytest.mark.parametrize('frame',[b'{broken\n',b'{"ok":true}',b'x'*32769+b'\n'])
def test_bad_transport_never_looks_like_missing_ride(monkeypatch,frame):
    game=Game();cr.register_reader(game,READER,{0:row()})
    monkeypatch.setattr(cr.socket,'create_connection',lambda *a,**k:Sock(frame))
    with pytest.raises(cr.RideReadError): read_ride(game,0)


def test_reader_session_cannot_change_during_episode():
    game=Game();cr.register_reader(game,READER,{0:row()})
    with pytest.raises(cr.RideReadError,match='session changed'):
        cr.register_reader(game,{**READER,'session':'other-session'},{0:row()})


def test_planner_does_not_swallow_json_corruption(monkeypatch):
    from gameplay import integrated
    def fail(*a,**k): raise json.JSONDecodeError('bad map response','{}',1)
    monkeypatch.setattr(integrated,'survey_park',fail)
    with pytest.raises(cr.NativeTransportError,match='map survey transport'):
        integrated.plan_sites(Game(),[],{})


def test_map_batches_cover_same_coordinates():
    from gameplay.construction import survey_park
    class MapGame:
        batches=[]
        def execute(self,ep,args=None):
            if ep=='get_map_size': data={'x':80,'y':80}
            elif ep=='get_elements_by_type': data=[{'tileX':40,'tileY':40,'type':'footpath'}]
            elif ep=='get_tiles':
                self.batches.append(dict(args)); data=[{'x':x,'y':y,'elements':[]} for x in range(args['x1'],args['x2']+1) for y in range(args['y1'],args['y2']+1)]
            else: raise AssertionError(ep)
            return {'success':True,'payload':data}
    game=MapGame(); s=survey_park(game,radius=24,tile_batch=8)
    assert len(s.cells)==49*49
    assert all(b['x2']-b['x1']<8 and b['y2']-b['y1']<8 for b in game.batches)
