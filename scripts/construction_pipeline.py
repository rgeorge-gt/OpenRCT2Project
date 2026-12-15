"""Map-informed, disposable-save construction survey and candidate tests.

Run from root: python scripts/construction_pipeline.py
Apply only after reviewing candidate JSON: python scripts/construction_pipeline.py --apply
Each attempted action starts a NEW headless game from the immutable baseline.
No cheats, no changes to your baseline save, no automatic training promotion.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from pyrct2.client import RCT2
from bridge.actions import verify_bridge
from gameplay.catalog import ActionSpec
from gameplay.construction import (
    survey_park, plan_construction, query,
    validate_construction_postcondition, spatial_precondition, MapQueryUnavailable,
    native_park_path_checker, diagnose_flat_ride_access
)
from gameplay.controller import dispatch

DEFAULT_BASE=Path.home()/'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'


def survey_candidates(baseline:Path, center, radius, cap, reserve):
    with RCT2.launch(str(baseline),headless=True,start_paused=True) as game:
        verify_bridge(game)
        survey=survey_park(game, center=center, radius=radius)
        cash=query(game,'park.cash')
        if type(cash) is not int: raise RuntimeError('Cash query returned non-integer')
        checker = native_park_path_checker(game)
        candidates=plan_construction(survey,cash_raw=cash,
                                     cash_reserve_raw=reserve,max_per_kind=cap,
                                     anchor_reachable=checker)
        reach_cache=checker.cache_info()
    return {'baseline_name':baseline.name,'cash_raw':cash,
            'anchor_reachability_checks': reach_cache.misses,
            'survey_area':list(survey.area),
            'map_size':list(survey.bounds),
            'connected_path_tiles':len(survey.reachable_paths),
            'inspected_tiles':len(survey.cells),
            'candidate_count':len(candidates),'candidates':candidates}


def try_candidate(baseline:Path,item:dict, reserve:int)->dict:
    record={'name':item['name'],'kind':item['kind'],'status':'ERROR',
            'notes':item.get('notes',''),'result':None}
    if item['kind'] not in {'path_line','stall_build','flat_ride_build'}:
        record['status']='SKIPPED_NONCONSTRUCTION';return record
    with RCT2.launch(str(baseline), headless=True, start_paused=True) as game:
        verify_bridge(game)
        cash_before=query(game,'park.cash')
        if cash_before < max(reserve,item['args'].get('min_cash_raw',0)):
            record['status']='SKIPPED_CASH_RESERVE'; return record
        if not spatial_precondition(game,item['kind'],item['args']):
            record['status']='PRECONDITION_FAILED'
            record['postcondition']='Footprint or route changed, blocked or disconnected before construction'
            return record
        before=query(game,'rides')
        before_ids={r['id'] for r in before}
        # Explicit opt-in on an ephemeral ActionSpec, NOT on training config.
        spec=ActionSpec(item['name'],item['kind'],item['args'],enabled=True,tested=False)
        try:
            result=dispatch(game,spec)
            postcondition,message=validate_construction_postcondition(
                game,item['kind'],item['args'],result,before_ids)
            cash_after=query(game,'park.cash')
            record.update(result=result,cash_delta_raw=cash_after-cash_before,
                          verified_mutation=postcondition,postcondition=message)
            if item['kind'] == 'flat_ride_build':
                record['connectivity_diagnostics'] = diagnose_flat_ride_access(
                    game,item['args'], result.get('ride_id')
                )
            if cash_after < reserve:
                record['status']='UNSAFE_CASH_RESERVE'
            elif not postcondition:
                record['status']='UNVERIFIED'
            elif item['kind']=='path_line':
                record['status']='PATH_TILE_VERIFIED'
            elif item['kind']=='flat_ride_build':
                record['status']='FLAT_RIDE_ACCESS_VERIFIED'
            else:
                record['status']='RIDE_PLACED_ACCESS_UNVERIFIED'
        except Exception as exc:
            record.update(status='REJECTED',error=f'{type(exc).__name__}: {exc}'[:600])
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=DEFAULT_BASE)
    p.add_argument('--center',type=int,nargs=2,metavar=('X','Y'),default=None)
    p.add_argument('--radius',type=int,default=14)
    p.add_argument('--max-per-kind',type=int,default=3)
    p.add_argument('--cash-reserve-raw',type=int,default=2000)
    p.add_argument('--apply',action='store_true',help='Execute candidate actions in disposable headless games')
    p.add_argument('--limit',type=int,default=3,help='Maximum candidates per type to apply')
    p.add_argument('--kinds',nargs='+',default=['path_line','stall_build','flat_ride_build'])
    p.add_argument('--outdir',type=Path,default=ROOT/'results')
    args=p.parse_args()
    if not args.baseline.is_file(): p.error(f'Baseline missing: {args.baseline}')
    center=tuple(args.center) if args.center else None
    args.outdir.mkdir(parents=True,exist_ok=True)
    try:
        data=survey_candidates(args.baseline,center,args.radius,args.max_per_kind,args.cash_reserve_raw)
    except MapQueryUnavailable as exc:
        print('\nMap API not available through installed bridge. No actions were executed.\n'+str(exc))
        raise SystemExit(2) from exc
    preview=args.outdir/'construction_candidates.json'
    preview.write_text(json.dumps(data,indent=2)+'\n')
    print('Survey:',data['survey_area'],'map:',data['map_size'])
    print('Coordinate-adjacent path component:',data['connected_path_tiles'])
    print('Actual anchor reachability checks:', data['anchor_reachability_checks'])
    print('Candidates:',Counter(c['kind'] for c in data['candidates']))
    if not any(c['kind']=='flat_ride_build' for c in data['candidates']):
        print('No flat ride with verified park-reachable anchors in this survey region.')
    print('Candidate preview:',preview)
    if not args.apply:
        print('READ ONLY. Review candidates; run with --apply to test on fresh disposable instances.')
        return
    records=[]
    counts=Counter()
    for candidate in data['candidates']:
        kind=candidate['kind']
        if kind not in args.kinds or counts[kind]>=args.limit:
            continue
        counts[kind]+=1
        print(f'Testing {candidate["name"]} {kind}: {candidate["args"]}',flush=True)
        record=try_candidate(args.baseline,candidate,args.cash_reserve_raw)
        print(' =>',record['status'], record.get('postcondition') or record.get('error') or '',flush=True)
        if record.get('connectivity_diagnostics'):
            summary = record['connectivity_diagnostics']
            print('    Anchor to park:',summary.get('queue_anchor_park_reachable'),
                  '| Queue to anchor:',summary.get('queue_reaches_anchor'),
                  '| Ride entrance:',summary.get('ride_access'),flush=True)
        records.append(record)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report=args.outdir/f'construction_validation_{stamp}.json'
    report.write_text(json.dumps({'survey':str(preview),'records':records},indent=2)+'\n')
    print('Validation report:',report)
    print('No construction actions were enabled in the training catalog.')

if __name__=='__main__':main()
