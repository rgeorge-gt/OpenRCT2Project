"""Declarative, fixed-size RL action catalog (no gameplay side effects)."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json

# All mutations must pass through permitted native gameplay actions.
ALLOWED_KINDS = {
    'wait', 'ride_price_delta', 'shop_price_delta', 'shop_status', 'ride_status',
    'ride_inspection', 'ride_refurbish', 'entrance_fee_delta',
    'ride_demolish', 'shop_demolish', 'facility_status', 'loan_borrow', 'staff_hire', 'staff_fire', 'staff_orders', 'marketing_park', 'research_funding', 'loan_repay',
    'path_line', 'stall_build', 'flat_ride_build', 'tracked_ride_station',
    'land_raise', 'scenery_place', 'staff_patrol', 'path_expand', 'path_remove', 'path_reroute', 'path_amenity',
}

@dataclass(frozen=True)
class ActionSpec:
    name: str
    kind: str
    args: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    tested: bool = False

    def __post_init__(self):
        if self.kind not in ALLOWED_KINDS:
            raise ValueError(f'Unsupported action kind: {self.kind}')
        if not self.name.strip():
            raise ValueError('Action name cannot be empty')


def read_catalog(path: str | Path) -> list[ActionSpec]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get('actions'), list):
        raise ValueError('Catalog JSON must contain an actions list')
    specs = [ActionSpec(**item) for item in payload['actions']]
    names = [a.name for a in specs]
    if len(names) != len(set(names)):
        raise ValueError('Action names must be unique')
    if not specs or specs[0].kind != 'wait' or not specs[0].enabled:
        raise ValueError('First action must be an enabled wait action')
    if len(specs) < 2:
        raise ValueError('More than one action is needed for RL')
    return specs


def action_table(specs: list[ActionSpec]) -> list[dict]:
    return [dict(index=i, name=a.name, kind=a.kind,
                 enabled=a.enabled, tested=a.tested, args=a.args)
            for i, a in enumerate(specs)]
