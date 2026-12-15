"""Read-only raw bridge observations validated for OpenRCT2 0.5.6.

Scenario status and park.guests are authoritative.  Per-guest happiness is
computed only from records whose isInPark flag is True.  Park cash changes
are NOT operating profit.  Monthly expense ledger is not exposed by the
installed bridge and is explicitly not guessed here.
"""
from statistics import fmean
from .observations import get_ride_observations
from .timing import get_elapsed_ticks


def payload(game, endpoint):
    result = game.execute(endpoint)
    if not result.get('success'):
        raise RuntimeError(f'{endpoint}: {result}')
    return result['payload']


def guest_summary(records):
    inside = [r for r in records if r.get('isInPark') is True]
    scores = [r['happiness'] for r in inside if isinstance(r.get('happiness'), int)]
    if not scores:
        return {'sample_size': 0, 'mean_happiness': None, 'unhappy_fraction': None,
                'all_entity_count': len(records)}
    return {'sample_size': len(scores),
            'mean_happiness': fmean(scores),
            'unhappy_fraction': sum(x <= 128 for x in scores) / len(scores),
            'all_entity_count': len(records)}


def park_snapshot(game, *, scenario_static=None, compact_guests=None, compact_rides=None):
    """Read the live park state, caching only immutable scenario metadata.

    Pass ``scenario_static`` from a validated snapshot *within the same loaded
    park*. The caller must clear that cache whenever the park is reloaded.
    Scenario status and all economic/guest data are always queried live.
    """
    park = payload(game, 'park')
    rides = get_ride_observations(game) if compact_rides is None else get_ride_observations(game, compact_rides=compact_rides)
    happiness = compact_guests if compact_guests is not None else guest_summary(payload(game, 'guests'))
    in_park = payload(game, 'park.guests')
    # State mismatch is diagnostic, not an unproven assertion about the game.
    return {'cash': park['cash'], 'bank_loan': park['bankLoan'],
            'park_value': park['value'], 'company_value': park['companyValue'],
            'entrance_fee': park['entranceFee'], 'rating': park['rating'],
            'guests': in_park, 'guest_happiness': happiness,
            'guest_count_discrepancy': in_park - happiness['sample_size'],
            'rides': rides, 'ticks': get_elapsed_ticks(game),
            **({'date':payload(game,'date'),'research':park['research'],
                'suggested_guest_maximum':park.get('suggestedGuestMaximum'),
                'max_bank_loan':park.get('maxBankLoan')} if compact_guests is not None else {}),
            'scenario_status': payload(game, 'scenario.status'),
            'scenario_objective': (scenario_static['scenario_objective']
                                   if scenario_static is not None
                                   else payload(game, 'scenario.objective')),
            'scenario_name': (scenario_static['scenario_name']
                              if scenario_static is not None
                              else payload(game, 'scenario.name'))}
