"""Read-only inventory of game-supplied ride objects and local saved TD6 designs.

This lists *availability*, not evidence of placement compatibility. The current
construction agent supports only loaded 3x3 stock flat rides and 1x1 shops.
"""
import csv
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pyrct2.client import RCT2
from pyrct2.objects import RideObjects

BASE=Path.home()/'Library/Application Support/OpenRCT2/save/RL_Economic_Baseline.park'
TRACK_DIR=Path.home()/'Library/Application Support/OpenRCT2/track'


def main():
    if not BASE.is_file():
        raise FileNotFoundError(BASE)
    records=[]
    with RCT2.launch(str(BASE),headless=True,start_paused=True) as game:
        for obj in RideObjects.all():
            try:
                loaded=game.objects.is_loaded(obj)
            except Exception:
                loaded=False
            category=obj.category
            if isinstance(category,list):category=','.join(category)
            if obj.tiles_x is None or obj.tiles_y is None:
                status='tracked_or_special_design_requires_adapter'
            elif obj.tiles_x==3 and obj.tiles_y==3:
                status='supported_stock_3x3_planner'
            elif obj.tiles_x==1 and obj.tiles_y==1 and 'stall' in str(category):
                status='supported_stock_stall_planner'
            else:
                status='needs_other_footprint_planner'
            records.append({'name':obj.name,'identifier':obj.identifier,
                            'ride_type':obj.ride_type,'category':category,
                            'tiles_x':obj.tiles_x,'tiles_y':obj.tiles_y,
                            'loaded':bool(loaded),'implementation':status})
    target=ROOT/'results/premade_ride_inventory.csv';target.parent.mkdir(exist_ok=True)
    with target.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    track_designs=list(TRACK_DIR.rglob('*.td6'))+list(TRACK_DIR.rglob('*.TD6')) if TRACK_DIR.exists() else []
    print('Source ride objects:',len(records))
    print('Loaded objects:',sum(r['loaded'] for r in records))
    print('Loaded and current planner-compatible:',
          sum(r['loaded'] and r['implementation'].startswith('supported') for r in records))
    print('Local saved TD6 designs:',len(track_designs),'(not yet placeable through this bridge)')
    print('Saved:',target)
    print('Loaded stock 3x3 flat rides:')
    for r in records:
        if r['loaded'] and r['implementation']=='supported_stock_3x3_planner':
            print('  ',r['name'],r['identifier'])

if __name__=='__main__':main()
