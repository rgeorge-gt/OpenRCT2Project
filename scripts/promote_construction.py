"""Explicitly build a training catalog from locally validated construction actions.

Example:
  python scripts/promote_construction.py --report results/construction_validation_YYYYMMDDTHHMMSSZ.json

Safety: only path tiles with verified postconditions are auto-eligible.
Stalls/flat rides require guest-route checks beyond evidence in this pipeline
and therefore cannot be promoted by this script.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--candidates',type=Path,default=ROOT/'results/construction_candidates.json')
    p.add_argument('--base-catalog',type=Path,default=ROOT/'config/actions.json')
    p.add_argument('--output',type=Path,default=ROOT/'config/actions_with_verified_paths.json')
    args=p.parse_args()
    report=json.loads(args.report.read_text())
    preview=json.loads(args.candidates.read_text())
    catalog=json.loads(args.base_catalog.read_text())
    accepted={r['name'] for r in report['records']
              if r.get('status')=='PATH_TILE_VERIFIED' and r.get('verified_mutation')}
    existing={a['name'] for a in catalog['actions']}
    added=[]
    for entry in preview['candidates']:
        if entry['name'] in accepted and entry['name'] not in existing:
            promoted={k:v for k,v in entry.items() if k in ('name','kind','args','enabled','tested')}
            promoted['enabled']=True
            promoted['tested']=True
            catalog['actions'].append(promoted)
            added.append(promoted['name'])
    if not added:
        raise SystemExit('No verified path actions to promote; training catalog not changed.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(catalog,indent=2)+'\n')
    print('Created:',args.output)
    print('Promoted:',added)
    print('Stall and flat-ride candidates still require full access validation.')

if __name__=='__main__':main()
