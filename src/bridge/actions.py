"""
Validated gameplay actions for OpenRCT2.

Tested configuration:
    OpenRCT2 0.5.6
    openrct2-bridge 1.8.0
    Bridge API 124
    pyrct2 0.10.0

Uses legitimate game actions, not cheats.
"""

TESTED_BRIDGE_VERSION = "1.8.0"
TESTED_API_VERSION = 124


def verify_bridge(game):
    """Reject bridge configurations we have not tested."""

    result = game.execute("get_version")

    if not result.get("success"):
        raise RuntimeError(f"Version query failed: {result}")

    version = result["payload"]

    if (
        version.get("pluginVersion") != TESTED_BRIDGE_VERSION
        or version.get("apiVersion") != TESTED_API_VERSION
    ):
        raise RuntimeError(
            f"Untested bridge configuration: {version}"
        )

    return version


def get_ride(game, ride_id):
    """Retrieve one ride without downloading the entire ride catalog."""
    from bridge.ride_index import read_ride

    ride = read_ride(game, ride_id)
    if ride is None:
        raise ValueError(f"Ride {ride_id} not found")
    return ride


def set_ride_price(game, ride_id, price_raw):
    """
    Change a ride's ticket price using a game action.

    Only operates on open attractions for the initial
    controlled pricing experiments.
    """

    verify_bridge(game)

    if type(price_raw) is not int or price_raw < 0:
        raise ValueError("Price must be a non-negative integer")

    ride = get_ride(game, ride_id)

    if (
        ride.get("classification") != "ride"
        or ride.get("status") != "open"
    ):
        raise ValueError("Target must be an open attraction")

    result = game.execute(
        "ridesetprice",
        {
            "ride": ride_id,
            "price": price_raw,
            "isPrimaryPrice": True,
        },
    )

    if not result.get("success"):
        raise RuntimeError(f"Price action failed: {result}")

    updated = get_ride(game, ride_id)
    actual_price = updated["price"][0]

    if actual_price != price_raw:
        raise RuntimeError(
            f"Price verification failed: "
            f"expected {price_raw}, got {actual_price}"
        )

    return {
        "ride_id": ride_id,
        "name": updated["name"],
        "price_raw": actual_price,
        "success": True,
    }