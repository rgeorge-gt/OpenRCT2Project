"""
Controlled simulation advancement for OpenRCT2.

Observed behavior:
OpenRCT2 0.5.6 + bridge 1.8.0 advances N+1
ticks when advance_ticks(N) is requested.

The correction is verified against the game clock.
"""


def get_elapsed_ticks(game):
    response = game.execute("date")

    if not response.get("success"):
        raise RuntimeError(f"Date query failed: {response}")

    return response["payload"]["ticksElapsed"]


def advance_exact_ticks(game, requested_ticks):
    """
    Advance exactly N simulation ticks.

    Requires a paused game and at least two ticks.
    Raises an error if actual advancement differs.
    """

    if not isinstance(requested_ticks, int) or requested_ticks < 2:
        raise ValueError("requested_ticks must be an integer >= 2")

    status = game.get_status()["payload"]

    if not status["paused"]:
        raise RuntimeError("Game must be paused before advancing")

    before = get_elapsed_ticks(game)

    # Compensate for verified +1 tick behavior
    game.advance_ticks(requested_ticks - 1)

    after = get_elapsed_ticks(game)
    actual_ticks = after - before

    if actual_ticks != requested_ticks:
        raise RuntimeError(
            f"Tick mismatch: requested {requested_ticks}, "
            f"advanced {actual_ticks}"
        )

    if not game.get_status()["payload"]["paused"]:
        raise RuntimeError("Game did not return to paused state")

    return actual_ticks