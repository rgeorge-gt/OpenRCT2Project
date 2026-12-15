"""Prevent regressions to bulk ride queries (oversized JSON frames)."""
from bridge.actions import get_ride
from bridge.observations import get_ride_observations
from bridge.ride_index import read_ride, known_ride_ids, remember_ride_id


class FakeGame:
    def __init__(self):
        self.rides = {
            0: {"id": 0, "name": "Pirate Ship 1", "classification": "ride",
                "status": "open", "price": [15], "totalCustomers": 8, "totalProfit": 88},
            1: {"id": 1, "name": "Candyfloss Stall 1", "classification": "stall",
                "status": "open", "price": [9], "totalCustomers": 0, "totalProfit": 0},
        }
        self.queries = []

    def execute(self, endpoint, params=None):
        assert endpoint == "rides"
        assert params is not None and "id" in params, "Bulk ride query forbidden"
        self.queries.append(params["id"])
        if params["id"] in self.rides:
            return {"success": True, "payload": self.rides[params["id"]]}
        return {"success": False, "error": "not_found"}


def test_filtered_query_returns_single_ride():
    game = FakeGame()
    assert get_ride(game, 0)["price"] == [15]
    assert read_ride(game, 25) is None
    assert all(isinstance(i, int) for i in game.queries)


def test_observations_discover_and_cache():
    game = FakeGame()
    first = get_ride_observations(game)
    assert [r["ride_id"] for r in first] == [0, 1]
    original_count = len(game.queries)
    second = get_ride_observations(game)
    assert second == first
    assert len(game.queries) == original_count + 2


def test_remember_constructed_ride():
    game = FakeGame()
    assert known_ride_ids(game) == (0, 1)
    game.rides[4] = {"id": 4, "name": "New Ride", "classification": "ride",
                     "status": "open", "price": [10], "totalCustomers": 0,
                     "totalProfit": 0}
    remember_ride_id(game, 4)
    assert [r["ride_id"] for r in get_ride_observations(game)] == [0, 1, 4]


def test_game_instance_caches_are_separate():
    a, b = FakeGame(), FakeGame()
    remember_ride_id(a, 4)
    assert 4 in known_ride_ids(a)
    assert 4 not in known_ride_ids(b)
