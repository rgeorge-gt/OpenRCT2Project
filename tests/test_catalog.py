import json
from pathlib import Path
import pytest
from gameplay.catalog import read_catalog

ROOT=Path(__file__).resolve().parents[1]

def test_catalog_loads():
    xs=read_catalog(ROOT/'config/actions.json')
    assert xs[0].kind=='wait'
    assert len(xs)>=20
    assert any(x.kind=='flat_ride_build' for x in xs)
    assert any(x.kind=='staff_hire' for x in xs)
    assert all(not x.enabled for x in xs if x.kind in ('flat_ride_build','path_line','tracked_ride_station'))

def test_duplicate_names_rejected(tmp_path):
    p=tmp_path/'bad.json';p.write_text(json.dumps({'actions':[
        {'name':'same','kind':'wait'}, {'name':'same','kind':'wait'}]}))
    with pytest.raises(ValueError,match='unique'):read_catalog(p)
