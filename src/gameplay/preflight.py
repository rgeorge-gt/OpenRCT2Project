"""Short mandatory capability gate; disposable baseline, no training data."""
import os
from time import perf_counter
from gameplay.catalog import ActionSpec
from gameplay.integrated import BUILD_KINDS, build_connected, demolish, extend_connected_path, DevelopmentIntegrityError
from gameplay.controller import dispatch
from bridge.accelerated import advance_native
from bridge.ride_index import read_ride
from bridge.compact_rides import RideReadError, is_transport_error


def validate_integrated(env, args, report):
    env.reset(seed=args.seed)
    try:
        # Confirm the live reader works before spending time on acceleration.
        rows=env.last_snapshot['finance']['compact_rides']
        if not rows: raise RuntimeError('Crazy Castle baseline has no native ride records')
        rid=min(rows)
        live=read_ride(env.game,rid)
        if live != rows[rid]: raise RideReadError('Live and paused compact ride records disagree')
        report['compact_ride_reader']={'verified':True,'rides':len(rows)}
        print(f'Compact ride reader verified: {len(rows)} attractions',flush=True)
        start=perf_counter(); _,_,_,_,info=env.step(0); elapsed=perf_counter()-start
        actual=info['ticks_advanced']; advance=info['runtime_timing']['advance_s']
        speed=actual/max(advance,1e-9);report['native_ticks_per_second']=round(speed,2)
        report['advancement_speedup_vs_dec14']=round(speed/39.49,2)
        # Conservative simulation-only upper workload; actual termination uses calendar.
        decisions=(args.q_episodes+6*args.eval_episodes)*args.steps+args.ppo_timesteps
        ticks=decisions*args.ticks
        episodes=args.q_episodes+args.ppo_timesteps/args.steps+6*args.eval_episodes
        hours=ticks/speed/3600
        report['projected_advancement_hours']=round(hours,2)
        other=max(0.,elapsed-advance); report['measured_other_seconds_per_decision']=round(other,3)
        projected=hours+(decisions*other+episodes*env.reset_diagnostics['total_s'])/3600
        if args.reward_scheme=='integrated_magnitude_v3':
            # Previous v0.6.0 training averaged ~3.30s non-advance per decision.
            # Use actual native remaining ticks from the baseline, plus overhead buffer.
            d=env.last_snapshot['date']
            remaining=max(0,(env.deadline_year*8-d['monthsElapsed'])*16384-d['monthProgress']//4+actual)
            train_decisions=args.q_episodes*((remaining+args.ticks-1)//args.ticks)+args.ppo_timesteps
            policy_count=6
            if getattr(args,'strategic_v080',False):
                from agents.strategic import curriculum_plan
                train_decisions+=32+sum((h+args.ticks-1)//args.ticks for _,h in curriculum_plan())
                policy_count+=1+int(args.masked_dqn)
                episodes+=6+args.eval_episodes*(policy_count-6)
            eval_decisions=policy_count*args.eval_episodes*((remaining+args.ticks-1)//args.ticks)
            projected=((train_decisions+eval_decisions)*args.ticks/speed
                       +train_decisions*max(other,3.30)+eval_decisions*max(other,1.0)
                       +episodes*env.reset_diagnostics['total_s']+180)/3600
            report['deadline_projection_basis']='v0.6.0 observed non-advance timings; approximate native remaining ticks; 3-minute reserve'
        if getattr(args,'strategic_v080',False):
            report['target_native_tps']=1000
            report['training_decisions_projected']=train_decisions
            report['eval_decisions_projected']=eval_decisions
            report['projected_advancement_hours']=round((train_decisions+eval_decisions)*args.ticks/speed/3600,2)
        report['projected_total_hours_at_baseline']=round(projected,2)
        print(f'Native advancement: {speed:.1f} ticks/s; projected total {projected:.2f} h at initial park size (not a guarantee)',flush=True)
        if speed < args.min_native_tps or projected > args.max_native_hours:
            raise RuntimeError('Acceleration gate failed; use the local fast-engine build or reduce training budget explicitly. See docs/INTEGRATED_NATIVE.md.')
    finally: env.close()
    if getattr(args,'strategic_v080',False):
        # Verify the larger TCP batches and cached planner produce identical results
        # from the same paused native map. No candidate or mask differences allowed.
        from gameplay.integrated import plan_sites
        env.reset(seed=args.seed)
        saved_batch=os.environ.get('OPENRCT2_RL_TILE_BATCH','8')
        try:
            os.environ['OPENRCT2_RL_TILE_BATCH']='8'
            start=perf_counter();reference,_=plan_sites(env.game,env.specs,env.last_snapshot,blocked=env._blocked_sites);reference_s=perf_counter()-start
            os.environ['OPENRCT2_RL_TILE_BATCH']=saved_batch
            cache={};start=perf_counter();first,_=plan_sites(env.game,env.specs,env.last_snapshot,blocked=env._blocked_sites,flat_cache=cache);first_s=perf_counter()-start
            start=perf_counter();repeat,_=plan_sites(env.game,env.specs,env.last_snapshot,blocked=env._blocked_sites,flat_cache=cache);repeat_s=perf_counter()-start
            same=reference==first==repeat
            report['planner_equivalence']={'passed':same,'reference_s':reference_s,'first_cached_s':first_s,'repeat_cached_s':repeat_s,'cached_footprints':len(cache)}
            if not same:raise RuntimeError('Cached planner or larger batches changed native candidate list')
            print('Planner equivalence verified:',report['planner_equivalence'],flush=True)
        finally:
            os.environ['OPENRCT2_RL_TILE_BATCH']=saved_batch
            env.close()
    report['development']={}
    report['construction_site_plans']={}
    for kind in ('flat_ride_build','stall_build'):
        env.reset(seed=args.seed)
        evidence=[]; report['development'][kind]=evidence
        try:
            # Supply capital via ordinary legal loan if baseline cash is tight.
            for _ in range(3):
                if env.last_snapshot['cash']>=30000:break
                idx=next((i for i,a in enumerate(env._resolved_specs) if a.kind=='loan_borrow' and env.get_action_mask()[i]),None)
                if idx is None:break
                dispatch(env.game,env._resolved_specs[idx],env.last_snapshot['finance'])
                advance_native(env.game,64,scheduler=bool(os.environ.get('OPENRCT2_RL_FAST_BINARY')))
                env.last_snapshot=env._snapshot();env._refresh_action_catalog()
            for attempt in range(12):
                mask=env.get_action_mask()
                options=[a for i,a in enumerate(env._resolved_specs) if mask[i] and a.kind==kind and (kind!='stall_build' or not any(x in a.name for x in ('restroom','information_kiosk')))]
                diagnostic=env._construction_warnings.get('site_diagnostics',{})
                report['construction_site_plans'].setdefault(kind,[]).append({
                    'attempt':attempt+1,'cash_raw':env.last_snapshot['cash'],
                    'bank_loan_raw':env.last_snapshot.get('bank_loan'),
                    'diagnostics':diagnostic,'warnings':dict(env._construction_warnings),
                    'candidates':[{'name':a.name,'enabled':a.enabled,'legal':bool(mask[i]),'args':a.args}
                                  for i,a in enumerate(env._resolved_specs) if a.kind==kind]})
                print(f'Development site search: {kind}; {len(options)} legal actions; '
                      f'{diagnostic.get("reachable_path_tiles",0)} reachable public path tiles; '
                      f'{diagnostic.get("clear_3x3_footprints",0)} clear 3x3 footprints',flush=True)
                if not options:break
                spec=options[0]
                try:
                    result=build_connected(env.game,spec)
                except (DevelopmentIntegrityError,RideReadError):raise
                except Exception as exc:
                    if is_transport_error(exc): raise
                    evidence.append({'action':spec.name,'site':spec.args.get('tile'),'error':str(exc)})
                    env._blocked_sites.add((spec.name,tuple(spec.args['tile'])))
                    env.last_snapshot=env._snapshot();env._site_specs=None;env._refresh_action_catalog()
                    continue
                evidence.append({'action':spec.name,'build':result})
                rid=result['ride_id']; row=read_ride(env.game,rid)
                sold=demolish(env.game,ActionSpec('preflight_demolition','ride_demolish' if kind=='flat_ride_build' else 'shop_demolish',{'ride_id':rid,'classification':row['classification']}))
                evidence[-1]['demolition']=sold
                print('Development verified:',kind,spec.name,sold,flush=True)
                break
            else:
                options=[]
            if not any('demolition' in e for e in evidence):
                report['construction_warnings']=env._construction_warnings
                raise RuntimeError(f'Mandatory {kind} build/open/connect/demolish gate failed; inspect integrated_preflight.json. No training started.')
        finally:env.close()
    # Standalone path extension has its own execution/rollback path. Verify it
    # on a disposable baseline too; a verified ride queue is not this test.
    env.reset(seed=args.seed)
    evidence=[]; report['development']['path_line']=evidence
    try:
        for attempt in range(8):
            mask=env.get_action_mask()
            options=[a for i,a in enumerate(env._resolved_specs) if mask[i] and a.kind=='path_line']
            if not options: break
            spec=options[0]
            try:
                result=extend_connected_path(env.game,spec)
            except (DevelopmentIntegrityError,RideReadError): raise
            except Exception as exc:
                if is_transport_error(exc): raise
                evidence.append({'action':spec.name,'site':spec.args.get('start'),'error':str(exc)})
                env._blocked_sites.add((spec.name,tuple(spec.args['start'])))
                env.last_snapshot=env._snapshot();env._site_specs=None;env._refresh_action_catalog()
                continue
            evidence.append({'action':spec.name,'build':result})
            print('Development verified: path_line',spec.name,result,flush=True)
            break
        if not any(e.get('build',{}).get('access_verified') for e in evidence):
            report['construction_warnings']=env._construction_warnings
            raise RuntimeError('Mandatory connected path extension gate failed; inspect integrated_preflight.json. No training started.')
    finally: env.close()
    if args.reward_scheme in ('integrated_magnitude_v2','integrated_magnitude_v3'):
        from gameplay.path_development import execute_path_edit
        report['expanded_path_checks']={}
        # Test new families separately, retaining mandatory core gates above.
        # Some maps legitimately lack candidates or loaded amenity objects.
        for name in ('expand_path_0','remove_safe_path','reroute_path_corner','place_bench','place_bin','place_lamp'):
            env.reset(seed=args.seed)
            try:
                mask=env.get_action_mask()
                spec=next((a for i,a in enumerate(env._resolved_specs) if a.name==name and mask[i]),None)
                evidence={'status':'unavailable','diagnostics':env._construction_warnings.get('path_edit_candidates',{})}
                if spec is not None:
                    try:evidence={'status':'verified','result':execute_path_edit(env.game,spec)}
                    except DevelopmentIntegrityError:raise
                    except Exception as exc:
                        if is_transport_error(exc):raise
                        evidence={'status':'native_rejected','error':str(exc),'args':spec.args}
                report['expanded_path_checks'][name]=evidence
                print('Expanded path check:',name,evidence['status'],flush=True)
            finally:env.close()
    report['passed']=True
