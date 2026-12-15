from types import SimpleNamespace
import pytest
from gameplay.catalog import ActionSpec
from gameplay.integrated import extend_connected_path, DevelopmentIntegrityError
from test_native_site_planner import MapGame, path


class PathGame(MapGame):
    def __init__(self, *, connect=True, cleanup=True, place_raises=False):
        super().__init__([path(10,6,80,8)])
        # MapGame stores rows as self.paths; expose the actual client-style API
        # separately while preserving the inherited read-only map behavior.
        self.rows=self.paths
        self.paths=SimpleNamespace(place=self.place)
        self.connect=connect; self.cleanup=cleanup; self.place_raises=place_raises
        self.paused=True; self.removed=[]; self.placed=0
    def tile(self,x,y):
        return dict(x=x,y=y,elements=[dict(type='surface',hasOwnership=y>5,
            baseZ=80,slope=0,waterHeight=0),*[p for p in self.rows if (p['tileX'],p['tileY'])==(x,y)]])
    def get_status(self): return {'success':True,'payload':{'paused':self.paused}}
    def unpause(self): self.paused=False
    def pause(self): self.paused=True
    def place(self,tile,queue):
        assert not self.paused and not queue
        self.placed+=1
        self.rows.append(path(tile.x,tile.y,80,8 if self.connect else 0))
        if self.connect:self.rows[0]['edges'] |= 2
        if self.place_raises:raise RuntimeError('native placement response rejected')
        return SimpleNamespace(cost=20)
    def execute(self,ep,args=None):
        if ep=='get_elements_by_type':
            return {'success':True,'payload':self.rows if args['type']=='footpath' else [self.gate]}
        if ep=='footpathremove':
            assert not self.paused
            self.removed.append(args)
            if not self.cleanup:return {'success':False}
            self.rows=[r for r in self.rows if (r['tileX']*32,r['tileY']*32,r['baseZ'])!=(args['x'],args['y'],args['z'])]
            self.rows[0]['edges'] &= ~2
            return {'success':True}
        return super().execute(ep,args)


def spec(): return ActionSpec('extend_path_0','path_line',dict(start=[10,7],end=[10,7],path_anchor=[10,6],queue=False))


def test_native_extension_verified_without_legacy_checker():
    g=PathGame()
    result=extend_connected_path(g,spec())
    assert result['access_verified'] and result['path_tiles']==[[10,7]]
    assert g.paused and g.placed==1 and not g.removed


def test_disconnected_extension_is_cleaned_and_recoverable():
    g=PathGame(connect=False)
    with pytest.raises(RuntimeError,match='native cleanup verified') as e:extend_connected_path(g,spec())
    assert not isinstance(e.value,DevelopmentIntegrityError)
    assert g.paused and len(g.rows)==1 and g.removed==[{'x':320,'y':224,'z':80}]


def test_partial_native_mutation_on_placement_error_is_cleaned():
    g=PathGame(place_raises=True)
    with pytest.raises(RuntimeError,match='native cleanup verified'):extend_connected_path(g,spec())
    assert g.paused and len(g.rows)==1


def test_cleanup_failure_is_fatal():
    g=PathGame(connect=False,cleanup=False)
    with pytest.raises(DevelopmentIntegrityError,match='native cleanup failed'):extend_connected_path(g,spec())
    assert g.paused and len(g.rows)==2


def test_stale_site_does_not_remove_existing_path():
    g=PathGame();g.rows.append(path(10,7,80,8))
    with pytest.raises(ValueError,match='no longer owned, flat and clear'):extend_connected_path(g,spec())
    assert g.placed==0 and g.removed==[]


def test_disconnected_anchor_is_rejected_before_placement():
    g=PathGame();g.rows[0]['edges']=0
    with pytest.raises(ValueError,match='anchor no longer reachable'):extend_connected_path(g,spec())
    assert g.placed==0 and not g.removed
