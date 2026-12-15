"""Offline tests for stable action indices and fail-closed build slots."""
from gameplay.catalog import ActionSpec
from gameplay.dynamic import resolve_dynamic_construction


def test_disabled_dynamic_slot_remains_disabled():
    specs=[ActionSpec('wait','wait'),
           ActionSpec('build','flat_ride_build',{'dynamic_site':True},enabled=False)]
    resolved, warnings=resolve_dynamic_construction(None,specs)
    assert resolved == specs
    assert warnings == {}


def test_missing_survey_disables_dynamic_without_disabling_operations(monkeypatch):
    def no_map(game, **kwargs):
        raise RuntimeError('offline map')
    monkeypatch.setattr('gameplay.dynamic.survey_park', no_map)
    specs=[ActionSpec('wait','wait'), ActionSpec('pirate','ride_price_delta',{'ride_id':0,'delta_raw':1}),
           ActionSpec('build','flat_ride_build',{'dynamic_site':True,'site_slot':0,
                                             'object_path':'RideObjects.gentle.MERRY_GO_ROUND'})]
    resolved, warnings=resolve_dynamic_construction(object(),specs)
    assert [s.name for s in resolved] == [s.name for s in specs]
    assert [s.enabled for s in resolved] == [True, True, False]
    assert 'survey' in warnings


def test_training_catalog_indices_stable():
    from pathlib import Path
    from gameplay.catalog import read_catalog
    root=Path(__file__).resolve().parents[1]
    specs=read_catalog(root/'config/actions_training_experimental.json')
    assert specs[0].name=='wait'
    assert len(specs)>=15
    assert any(a.kind=='flat_ride_build' and a.args.get('dynamic_site') for a in specs)
    assert all(a.args.get('tile') != [0,0] for a in specs if a.kind=='flat_ride_build')
