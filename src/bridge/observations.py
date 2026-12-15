"""
Read-only observations from OpenRCT2.

Uses raw pyrct2 bridge responses to avoid the
Pydantic schema mismatch with OpenRCT2 0.5.6.
"""


def get_ride_observations(game, *, compact_rides=None):
    """Retrieve compact observations with filtered per-ID ride queries.

    Avoid the enormous unfiltered ``game.execute("rides")`` response.
    """
    from bridge.ride_index import known_ride_ids, read_ride

    observations = []
    ids = known_ride_ids(game) if compact_rides is None else sorted(compact_rides)
    for ride_id in ids:
        ride = read_ride(game, ride_id) if compact_rides is None else compact_rides[ride_id]
        if ride is None:
            continue
        prices = ride.get("price") or []
        observations.append({
            "ride_id": ride.get("id"),
            "name": ride.get("name"),
            "type": ride.get("type"),
            "classification": ride.get("classification"),
            "status": ride.get("status"),
            "price_raw": prices[0] if prices else None,
            "prices_raw": prices,
            "total_customers": ride.get("totalCustomers"),
            "total_profit_raw": ride.get("totalProfit"),
        })
    return observations


def get_operating_rides(observations):
    """Return only open attractions."""

    return [
        ride for ride in observations
        if ride["classification"] == "ride"
        and ride["status"] == "open"
    ]


def calculate_ride_changes(before, after):
    """Calculate changes in cumulative ride statistics."""

    before_by_id = {
        ride["ride_id"]: ride for ride in before
    }

    changes = []

    for current in after:
        previous = before_by_id.get(current["ride_id"])

        if previous is None:
            continue

        old_customers = previous["total_customers"]
        new_customers = current["total_customers"]
        old_profit = previous["total_profit_raw"]
        new_profit = current["total_profit_raw"]

        if None in (
            old_customers, new_customers,
            old_profit, new_profit
        ):
            continue

        changes.append({
            "ride_id": current["ride_id"],
            "name": current["name"],
            "new_customers": new_customers - old_customers,
            "profit_change_raw": new_profit - old_profit,
        })

    return changes