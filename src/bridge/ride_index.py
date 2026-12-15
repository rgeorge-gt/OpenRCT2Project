"""Small, filtered ride queries for the OpenRCT2 bridge.

The unfiltered ``rides`` endpoint can return a very large JSON frame that
fails to decode in the current pyrct2/bridge combination.  The upstream
``pyrct2.park.RidesProxy.get`` already uses the ``{"id": ride_id}`` filter.
We use that same supported API without its incompatible Pydantic model.

IDs for each game process are discovered once and cached.  After construction,
register new IDs with :func:`remember_ride_id`.  Enumeration is deliberately
bounded; it may need adjustment for maps with extremely sparse ride IDs.
"""
from __future__ import annotations

from weakref import WeakKeyDictionary

# Per-game state; no global game state leaks into a new RCT2.launch() episode.
_KNOWN: WeakKeyDictionary = WeakKeyDictionary()


def read_ride(game, ride_id: int) -> dict | None:
    """Read one ride via the bridge's existing ID-filtered endpoint.

    Missing ride IDs are normal when scanning the small ID space.  Unexpected
    bridge errors must propagate rather than masquerade as absent rides.
    """
    if type(ride_id) is not int or ride_id < 0:
        raise ValueError(f"ride_id must be a non-negative integer: {ride_id!r}")
    from .compact_rides import has_reader, read_live
    if has_reader(game):
        return read_live(game, ride_id)
    response = game.execute("rides", {"id": ride_id})
    if not isinstance(response, dict):
        raise RuntimeError(f"Unexpected ride response: {type(response).__name__}")
    if not response.get("success"):
        if response.get("error") == "not_found":
            return None
        raise RuntimeError(f"Ride {ride_id} query failed: {response}")
    payload = response.get("payload")
    if payload is None:
        return None
    if isinstance(payload, list):
        if not payload:
            return None
        if len(payload) != 1:
            raise ValueError("Filtered ride query returned multiple rides")
        payload = payload[0]
    if not isinstance(payload, dict) or payload.get("id") != ride_id:
        raise ValueError(f"Malformed filtered ride response for {ride_id}")
    return payload


def known_ride_ids(game) -> tuple[int, ...]:
    """Discover ride IDs once on the current game instance, then cache them.

    Stops after six consecutive absent IDs following at least one existing
    ride. This works for contiguous Crazy Castle ride IDs; for sparse maps,
    use a different discovery limit or explicit ride-ID registry.
    """
    if game not in _KNOWN:
        found = []
        misses = 0
        for ride_id in range(128):
            if read_ride(game, ride_id) is not None:
                found.append(ride_id)
                misses = 0
            else:
                misses += 1
                if found and misses >= 6:
                    break
        _KNOWN[game] = set(found)
    return tuple(sorted(_KNOWN[game]))


def remember_ride_id(game, ride_id: int) -> None:
    """Track a newly created attraction without listing all rides."""
    if type(ride_id) is not int or ride_id < 0:
        raise ValueError(f"Invalid new ride ID: {ride_id!r}")
    known_ride_ids(game)
    _KNOWN[game].add(ride_id)


def forget_ride_id(game, ride_id: int) -> None:
    """Forget an engine-confirmed demolition; native ride IDs may be reused."""
    if game in _KNOWN:
        _KNOWN[game].discard(ride_id)


def set_known_ride_ids(game, ids):
    """Replace registry from the native compact snapshot, without ID probing."""
    _KNOWN[game] = set(ids)
