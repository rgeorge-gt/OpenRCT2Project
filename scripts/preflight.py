"""Offline project checks; does not launch OpenRCT2."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from gameplay.catalog import read_catalog

base=Path.home()/'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'
specs=read_catalog(ROOT/'config/actions.json')
print('Python:',sys.version.split()[0])
print('Project:',ROOT)
print('Baseline exists:',base.is_file(), str(base))
print('Catalog entries:',len(specs),'enabled:',sum(s.enabled for s in specs),
      'enabled and tested:',sum(s.enabled and s.tested for s in specs))
print('Unvalidated enabled:',[s.name for s in specs if s.enabled and not s.tested])
print('Ready to run notebooks; see README for safe live-game validation.')
