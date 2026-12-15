"""Resolve fixed-index, map-aware *stock* construction choices.

Only existing loaded ride objects are eligible. This module does not load or
unlock game objects, create a coaster track, or use cheats. The RL action index
stays stable; the placement plan is refreshed after each construction attempt.

Only 3x3 square flat rides are supported by this first adaptive planner.
Other flat-ride footprints and saved TD6 coaster designs need a different
placement adapter; they are deliberately not represented as playable actions.
"""
from __future__ import annotations

from collections import defaultdict

from .catalog import ActionSpec
from .construction import survey_park, plan_construction, native_park_path_checker


def _loaded(game, object_path: str) -> bool:
    from .controller import _resolve_object
    try:
        obj = _resolve_object(object_path)
        return bool(game.objects.is_loaded(obj))
    except Exception:
        return False


def resolve_dynamic_construction(game, specs: list[ActionSpec], *, reserve_raw=2000,
                                 survey_radius=20, max_per_kind=5):
    """Return resolved specs and a textual summary of unavailable slots.

    A disabled action stays disabled. Failure to obtain map data disables only
    dynamic construction actions, not the park-management actions.
    """
    dynamic = [s for s in specs if s.enabled and s.args.get('dynamic_site')]
    if not dynamic:
        return list(specs), {}
    warnings = {}
    try:
        survey = survey_park(game, radius=survey_radius)
        checker = native_park_path_checker(game)
        cash_result = game.execute('park.cash')
        if not cash_result.get('success'):
            raise RuntimeError(f"park.cash: {cash_result}")
        candidates = plan_construction(
            survey, cash_raw=cash_result['payload'],
            cash_reserve_raw=reserve_raw, max_per_kind=max_per_kind,
            anchor_reachable=checker,
        )
        grouped = defaultdict(list)
        for c in candidates:
            grouped[c['kind']].append(c['args'])
    except Exception as exc:
        warnings['survey'] = f'{type(exc).__name__}: {exc}'
        grouped = defaultdict(list)

    resolved = []
    for spec in specs:
        if not spec.enabled or not spec.args.get('dynamic_site'):
            resolved.append(spec)
            continue
        args = dict(spec.args)
        args.pop('dynamic_site', None)
        slot = int(args.pop('site_slot', 0))
        if slot < 0:
            raise ValueError('site_slot cannot be negative')
        options = grouped[spec.kind]
        if slot >= len(options):
            resolved.append(ActionSpec(spec.name, spec.kind, args, enabled=False, tested=False))
            warnings[spec.name] = 'No eligible map placement in current survey'
            continue
        if spec.kind in ('flat_ride_build', 'stall_build'):
            if not _loaded(game, args['object_path']):
                resolved.append(ActionSpec(spec.name, spec.kind, args, enabled=False, tested=False))
                warnings[spec.name] = f"Ride object not loaded: {args['object_path']}"
                continue
        plan = dict(options[slot])
        plan.update(args)  # The agent chooses ride type; planner chooses legal candidate site.
        resolved.append(ActionSpec(spec.name, spec.kind, plan, enabled=True, tested=False))
    return resolved, warnings
