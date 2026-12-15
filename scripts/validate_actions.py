"""Live, one-action-per-fresh-park validation for opt-in management operations.

Never edits the saved Crazy Castle baseline. "ACCEPTED" means the native
bridge returned success and any immediate postcondition in dispatch passed;
long-run economic effects still require training/evaluation. Requires macOS
OpenRCT2, installed telemetry plugin, and generated bridge bindings.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
from time import time_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gameplay.catalog import read_catalog
from gameplay.controller import legal_mask, dispatch
from bridge.telemetry import park_snapshot
from bridge.finance import read_export
from bridge.actions import verify_bridge
from bridge.timing import advance_exact_ticks
from pyrct2.client import RCT2

DEFAULT_BASE = Path.home() / 'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'
FINANCE_KINDS = {'entrance_fee_delta', 'staff_fire', 'staff_orders',
                 'ride_inspection', 'ride_refurbish'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--catalog', type=Path,
                        default=ROOT / 'config/actions_economic_validation.json')
    parser.add_argument('--finance-store', type=Path, default=None)
    parser.add_argument('--names', nargs='*', help='Only test the specified action names')
    parser.add_argument('--setup-names', nargs='*', default=[],
                        help='Apply these enabled catalog actions first in each fresh disposable park')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/action_validation.csv')
    args = parser.parse_args()
    specs = read_catalog(args.catalog)
    if args.names or args.setup_names:
        unknown = (set(args.names or []) | set(args.setup_names)) - {s.name for s in specs}
        if unknown:
            parser.error(f'Unknown action name(s): {sorted(unknown)}')
    setup_specs = [next(s for s in specs if s.name == name) for name in args.setup_names]
    if any(not s.enabled for s in setup_specs):
        parser.error('--setup-names actions must be enabled in the validation catalog')
    target = [s for s in specs if s.enabled and s.kind != 'wait' and
              (not args.names or s.name in args.names)]
    if not args.baseline.is_file():
        parser.error(f'Baseline not found: {args.baseline}')
    records = []
    for index, spec in enumerate(target, 1):
        print(f'[{index}/{len(target)}] {spec.name}...', flush=True)
        status, message = 'FAILED', ''
        try:
            started_ns = time_ns()
            with RCT2.launch(str(args.baseline), headless=True, start_paused=True) as game:
                verify_bridge(game)
                before = park_snapshot(game)
                finance = None
                try:
                    finance = read_export(before['ticks'], args.finance_store,
                                          not_before_ns=started_ns)
                except RuntimeError as exc:
                    if spec.kind in FINANCE_KINDS:
                        raise RuntimeError(f'Finance plugin required for {spec.name}: {exc}') from exc
                # Optional legal setup sequence makes dependent actions testable:
                # e.g., open a closed stall before adjusting its sale price.
                for setup in setup_specs:
                    setup_mask = legal_mask(game, specs, snapshot=finance)
                    if not setup_mask[specs.index(setup)]:
                        raise RuntimeError(f'Setup action masked: {setup.name}')
                    dispatch(game, setup, snapshot=finance)
                    advance_exact_ticks(game, 32)
                    before = park_snapshot(game)
                    try:
                        finance = read_export(before['ticks'], args.finance_store,
                                              not_before_ns=started_ns)
                    except RuntimeError as exc:
                        if spec.kind in FINANCE_KINDS:
                            raise RuntimeError(f'Finance plugin required after setup: {exc}') from exc
                mask = legal_mask(game, specs, snapshot=finance)
                idx = specs.index(spec)
                if not mask[idx]:
                    status = 'MASKED'
                    message = ('Preconditions disallow action in this saved park; '
                               'not a native-action failure')
                else:
                    result = dispatch(game, spec, snapshot=finance)
                    after = park_snapshot(game)
                    status = 'ACCEPTED'
                    message = (f'cash_delta={after["cash"]-before["cash"]}; '
                               f'guests_delta={after["guests"]-before["guests"]}; '
                               f'result={str(result)[:300]}')
        except Exception as exc:
            message = f'{type(exc).__name__}: {exc}'[:600]
        records.append({'action': spec.name, 'kind': spec.kind,
                        'status': status, 'details': message})
        print(f'  {status}: {message[:200]}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['action', 'kind', 'status', 'details'])
        writer.writeheader()
        writer.writerows(records)
    print(f'\nSaved: {args.output} (tested flags are NEVER updated automatically)')
    if any(r['status'] == 'FAILED' for r in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
