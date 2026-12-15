"""Offline ledger parser and reward tests: no game simulation required."""
import pytest
from bridge.finance import CATEGORIES, OPERATING_CATEGORIES, parse_export, operating_change
from rewards.objectives import EconomicWeights, calculate_economic_reward


def export_value(ticks=256, amount=0):
    ledger = {k: 0 for k in CATEGORIES}
    ledger['park_ride_tickets'] = amount
    return {'openrct2.rl_economic_telemetry.v1': {
        'schema': 1, 'ticks': ticks, 'month': 4,
        'cumulative': ledger, 'staff': [], 'rides': {},
        'entrance_fee_allowed': False}}



def test_real_openrct2_nested_sharedstorage_format():
    # The 0.5.6 scripting API interprets dotted keys as JSON namespaces.
    flat = export_value(256, 400)
    payload = flat['openrct2.rl_economic_telemetry.v1']
    actual_shape = {'openrct2': {'rl_economic_telemetry': {'v1': payload}}}
    parsed = parse_export(actual_shape, 256)
    assert parsed['ledger']['park_ride_tickets'] == 400
    assert parsed['ticks'] == 256


def test_nested_export_error_is_preserved():
    payload = export_value()['openrct2.rl_economic_telemetry.v1']
    payload['error'] = 'Native game API failed'
    actual_shape = {'openrct2': {'rl_economic_telemetry': {'v1': payload}}}
    with pytest.raises(RuntimeError, match='Native game API failed'):
        parse_export(actual_shape, 256)


def test_finance_parser_and_economic_profit():
    b = parse_export(export_value(256, 400), 256)
    a = parse_export(export_value(288, 600), 288)
    change = operating_change(b, a)
    assert change['operating_profit_raw'] == 200
    assert b['entrance_fee_allowed'] is False
    assert len(OPERATING_CATEGORIES) > 2


def test_invalid_financial_export_fails_closed():
    with pytest.raises(RuntimeError, match='stale'):
        parse_export(export_value(100), 300)
    invalid = export_value()
    invalid['openrct2.rl_economic_telemetry.v1']['cumulative']['wages'] = 'unknown'
    with pytest.raises(RuntimeError, match='Invalid native finance'):
        parse_export(invalid, 256)
    invalid = export_value()
    invalid['openrct2.rl_economic_telemetry.v1']['error'] = 'Game API error'
    with pytest.raises(RuntimeError, match='Game API error'):
        parse_export(invalid, 256)


def test_ledger_excludes_capital_and_interest():
    b = parse_export(export_value(), 256)
    payload = export_value(288)
    x = payload['openrct2.rl_economic_telemetry.v1']['cumulative']
    x.update({'ride_construction': -7000, 'interest': -30,
              'wages': -120, 'park_ride_tickets': 300})
    a = parse_export(payload, 288)
    change = operating_change(b, a)
    assert change['operating_profit_raw'] == 180
    assert change['excluded_capital_raw'] == -7000
    assert change['excluded_interest_raw'] == -30


def state(finance, happiness=190, rating=800, guests=100):
    return {'finance': finance, 'guest_happiness': {'mean_happiness': happiness},
            'rating': rating, 'guests': guests, 'scenario_status': 'inProgress'}


def test_economic_reward_preserves_happiness_and_rating_constraints():
    b = parse_export(export_value(256, 10), 256)
    a = parse_export(export_value(288, 510), 288)
    reward, detail = calculate_economic_reward(state(b), state(a))
    assert detail['operating_profit_raw'] == 500
    assert detail['happiness_threshold_met'] and detail['park_rating_threshold_met']
    assert reward > 0
    penalized, detail2 = calculate_economic_reward(
        state(b), state(a, happiness=100, rating=300))
    assert penalized < reward
    assert not detail2['happiness_threshold_met']


def test_economic_reward_without_finance_refuses_proxy():
    with pytest.raises(ValueError, match='verified native finance'):
        calculate_economic_reward(state(None), state(None))


def test_export_rejects_malformed_staff_records():
    bad=export_value()
    bad['openrct2.rl_economic_telemetry.v1']['staff']=[{'id':1,'staff_type':1}]
    with pytest.raises(RuntimeError, match='Invalid staff'):
        parse_export(bad,256)


def test_export_retries_incomplete_write(tmp_path, monkeypatch):
    import json
    from bridge import finance
    path = tmp_path/'plugin.store.json'
    path.write_text('{')
    monkeypatch.setattr(finance, 'sleep', lambda _: path.write_text(json.dumps(export_value())))
    assert finance.read_export(256, path, timeout_s=1)['ticks'] == 256
    path.write_text(json.dumps(export_value(1)))
    with pytest.raises(RuntimeError, match='stale'):
        finance.read_export(256, path, timeout_s=0)
