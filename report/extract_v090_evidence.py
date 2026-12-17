"""Extract manuscript evidence from the completed v0.9 archive; no game execution."""
from pathlib import Path
import csv, hashlib, io, json, sys, zipfile
root = Path(__file__).resolve().parent
archive = Path(sys.argv[1])
out = root / 'evidence'
out.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    prefix = next(n for n in z.namelist() if n.endswith('/policy_comparison.csv')).rsplit('/', 1)[0] + '/'
    policies = list(csv.DictReader(io.StringIO(z.read(prefix+'policy_comparison.csv').decode())))
    (out/'v090_completed_episodes.csv').write_bytes(z.read(prefix+'policy_comparison.csv'))
    for name in ('run_status.json','demonstration_audit.json','configuration.json'):
        data=json.loads(z.read(prefix+name))
        if name=='configuration.json':
            data['baseline']=Path(data['baseline']).name
        (out/('v090_'+name)).write_text(json.dumps(data,indent=2)+'\n')
    months, detailed, errors = [], [], []
    for policy in policies:
        key=policy['policy']
        for snap in json.loads(z.read(prefix+key+'/monthly_snapshots.json')):
            months.append(dict(policy=key, decision=snap['decision'], **snap['metrics'],
                               operating_profit_raw=snap.get('operating_profit_raw')))
        decisions=list(csv.DictReader(io.StringIO(z.read(prefix+key+'/decisions.csv').decode())))
        detailed.extend(dict(policy=key, **{k:r[k] for k in ('decision','month','ticks','guests','rating','native_status','capacity','cash_raw','loan_raw','operating_profit_raw')}) for r in decisions)
        errors.extend(dict(policy=key,decision=r['decision'],action=r['action'],error=r['error']) for r in decisions if r['error'])
        assert len(decisions)==int(policy['steps'])
        assert max(int(r['guests']) for r in decisions)==int(policy['peak_guests'])
        assert decisions[-1]['native_status']==policy['native_status']
        assert decisions[-1]['guests']==policy['final_guests']
    for name, rows in [('v090_monthly_progress.csv',months),('v090_decision_metrics.csv',detailed),('v090_action_errors.csv',errors)]:
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (out/'v090_archive_sha256.txt').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n')
