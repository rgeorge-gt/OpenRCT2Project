"""Short same-save, same-action, same-tick comparison before fast training.
Not a proof of equivalence across four years. No training on probe trajectories.
"""
import os
from .accelerated import advance_native,set_native_speed
from .timing import advance_exact_ticks
from gameplay.controller import dispatch


def fingerprint(s):
    return dict(ticks=s['ticks'],cash=s['cash'],loan=s['bank_loan'],guests=s['guests'],rating=s['rating'],
                date=s['date'],status=s['scenario_status'],happiness=s['guest_happiness'],
                capacity=s.get('suggested_guest_maximum'),rides=s['rides'],
                ledger=s['finance']['ledger'],staff=s['finance']['staff'],maintenance=s['finance']['maintenance_rides'])


def verify_fast_fidelity(env,args,report):
    binary=os.environ.get('OPENRCT2_RL_FAST_BINARY')
    if not binary: raise RuntimeError('1000-tps profile requires the locally compiled fast engine')
    # Align startup ticks using only native stepping, never writing time.
    traces={}; target=int(args.baseline_reference.get('signature',[29752])[0])+64
    try:
        for engine in ('stock','fast'):
            if engine=='stock':os.environ.pop('OPENRCT2_RL_FAST_BINARY',None)
            else:os.environ['OPENRCT2_RL_FAST_BINARY']=binary
            env.reset(seed=args.seed)
            try:
                set_native_speed(env.game,1)
                sock=getattr(getattr(env.game,'_connection',None),'_socket',None)
                if sock is not None:sock.settimeout(300.)
                def advance(n):
                    if engine=='fast':
                        actual=advance_native(env.game,n,scheduler=True)
                        if actual!=n:raise RuntimeError('Fidelity probe requires exact tick alignment')
                    else:advance_exact_ticks(env.game,n)
                start=env.last_snapshot['ticks'];advance(target-start)
                s=env._snapshot(); env.last_snapshot=s;env._refresh_action_catalog()
                records=[fingerprint(s)]
                for action_name in ('wait','hire_mechanic','wait','hire_handyman'):
                    mask=env.get_action_mask()
                    i=next((i for i,a in enumerate(env._resolved_specs) if a.name==action_name and mask[i]),None)
                    # Fail if requested action differs; only wait is allowed to be no-op.
                    if i is None:raise RuntimeError(f'Fidelity action unavailable: {action_name}')
                    dispatch(env.game,env._resolved_specs[i],env.last_snapshot['finance'])
                    advance(128)
                    s=env._snapshot();env.last_snapshot=s;env.steps+=1;env._refresh_action_catalog()
                    records.append(fingerprint(s))
                traces[engine]=records
            finally:env.close()
        report['fidelity']={'actions':['wait','hire_mechanic','wait','hire_handyman'],'ticks_per_action':128,
                            'passed':traces['stock']==traces['fast'],'traces':traces}
        if traces['stock']!=traces['fast']:
            raise RuntimeError('Fast engine fidelity probe differs from stock; see preflight JSON. No training started.')
        print('Fast engine fidelity probe passed: matching native snapshots after fixed actions/ticks',flush=True)
    finally:
        os.environ['OPENRCT2_RL_FAST_BINARY']=binary
