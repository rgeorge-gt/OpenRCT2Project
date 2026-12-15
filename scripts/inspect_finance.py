"""Display the read-only plugin's last financial export (no game mutations)."""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bridge.finance import CATEGORIES, OPERATING_CATEGORIES, default_store, get_export_payload

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--finance-store', type=Path, default=default_store())
a = p.parse_args()
store = a.finance_store.expanduser()
if not store.is_file():
    p.error(f'Missing plugin store: {store}. See docs/ECONOMIC_BENCHMARK.md')
raw = json.loads(store.read_text())
payload = get_export_payload(raw) or {}
if payload.get('error'):
    p.error(f'Plugin reported an error: {payload["error"]}')
if not payload.get('cumulative'):
    p.error('No finance export found. Start OpenRCT2 and inspect plugin load logs.')
print('Exported tick:', payload.get('ticks'), 'month:', payload.get('month'))
for key in CATEGORIES:
    value = payload['cumulative'].get(key)
    print(f'{key:24} {value:12}')
print('\nManagement operating net (signed raw game units):',
      sum(payload['cumulative'].get(k, 0) for k in OPERATING_CATEGORIES))
print('Staff records:', len(payload.get('staff', [])),
      'Ride records:', len(payload.get('rides', {})),
      'Entr fee allowed:', payload.get('entrance_fee_allowed'))
print('Validate 1) expense signs, 2) actual cash units, 3) freshness versus game tick before live training.')
