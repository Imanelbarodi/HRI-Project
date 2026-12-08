"""V10.1: Participant-based data collection for four authority conditions for the local simulated MuJoCo delta robot.
Reuses the existing Monte Carlo simulation and trained detector feature schema.
Keep upstream robot attribution/license. No hardware interfaces. Optional Gemini telemetry API.
Only load joblib bundles you generated yourself and trust.
GUI: python topa_simulation_v10_1.py
Use the GUI for paced decisions; mock is the default AI backend.
"""
import argparse
import os
from collections import deque
from gemini_agent_v8 import Advisor, DEFAULT_MODEL, PROMPT_VERSION, PROMPT, SCHEMA
from authority_policy import Policy, MODES
import experiment_storage_v10_1 as study
from decision_window_v10_1 import DecisionWindow, human_enabled
from scenario_environment_v10 import replay_environment
from dataclasses import asdict, replace
from copy import copy
import json
import time
import hashlib
import threading
import queue
import traceback
from pathlib import Path
from datetime import datetime
from contextlib import nullcontext
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import topa_monte_carlo as mc
import topa_detector as detector

ROOT = Path(__file__).resolve().parent
TARGETS = detector.TARGETS

class OnlineDetector:
    """Stateful causal feature extraction with exactly the V1 batch convention."""
    def __init__(self, bundle):
        self.bundle = bundle
        self.dt = float(bundle['dt'])
        self.taus = tuple(bundle['taus'])
        if self.taus != tuple(detector.TAUS):
            raise ValueError('Detector time constants differ from feature implementation.')
        self.alpha = -np.expm1(-self.dt/np.asarray(self.taus))[:, None]
        self.center = np.asarray(bundle['center']); self.scale = np.asarray(bundle['scale'])
        self.n = int(bundle['consecutive'])
        self.smooth = None
        self.count = {target: 0 for target in TARGETS}
        self.last_time = None
        if self.center.shape != (8,9) or self.scale.shape != (8,9) or np.any(self.scale <= 0):
            raise ValueError('Invalid phase baseline.')
        if self.n < 1 or not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('Invalid detector timing.')
        if set(bundle['models']) != set(TARGETS):
            raise ValueError('Unexpected detector targets.')

    def update(self, sample):
        t = float(sample['time_s']); phase = int(sample['phase_id'])
        if not 0 <= phase < detector.PHASES:
            raise ValueError('Unexpected phase ID.')
        if self.last_time is not None and not np.isclose(t-self.last_time,self.dt,rtol=0,atol=1e-9):
            raise ValueError('Detector sample interval differs from training.')
        self.last_time = t
        r = np.r_[1000*(sample['xyz_observed_m']-sample['xyz_des_m']),
                  1000*(sample['q_observed_rad']-sample['q_des_rad']),
                  sample['qdot_observed_rad_s']-sample['qdot_des_rad_s']]
        if not np.isfinite(r).all(): raise ValueError('Nonfinite sensor residual.')
        z = (r-self.center[phase])/self.scale[phase]
        norms = np.array([np.linalg.norm(v[i:i+3]) for v in (r,z) for i in (0,3,6)])
        if self.smooth is None:
            self.smooth = np.tile(norms, (len(self.taus),1))
            growth = np.zeros(6)
        else:
            prev = self.smooth[1].copy()
            self.smooth += self.alpha*(norms-self.smooth)
            growth = (self.smooth[1]-prev)/self.dt
        x = np.r_[z,norms,self.smooth.ravel(),growth,
                  np.linalg.norm(sample['qdot_des_rad_s']),np.eye(detector.PHASES)[phase]]
        if len(x) != len(self.bundle['feature_names']): raise ValueError('Feature dimension mismatch.')
        probs = {}; alerts = {}
        for target in TARGETS:
            m = self.bundle['models'][target]
            p = float(detector.calibrated_predict(m['model'],m['calibrator'],x[None,:])[0])
            if not np.isfinite(p): raise ValueError('Nonfinite probability.')
            probs[target] = p
            self.count[target] = self.count[target]+1 if p >= m['threshold'] else 0
            alerts[target] = self.count[target] >= self.n
        return x, probs, alerts


def locate_model(path, dataset):
    if path is not None: return path.expanduser().resolve()
    if dataset is not None: return dataset.resolve()/'detector_results'/'detector.joblib'
    candidates = list((ROOT/'monte_carlo_results').glob('mc_*/detector_results/detector.joblib'))
    if not candidates: raise FileNotFoundError('No trained model found; specify --detector PATH.')
    return max(candidates,key=lambda p:p.stat().st_mtime)


def parity(obs, online_features, probs, alarms, bundle):
    X, names = detector.features(obs,bundle['center'],bundle['scale'],bundle['dt'])
    if list(names) != list(bundle['feature_names']): raise ValueError('Feature name/order mismatch.')
    result={'feature_max_abs_difference':float(np.max(np.abs(X-online_features)))}
    np.testing.assert_allclose(online_features,X,rtol=1e-9,atol=1e-8)
    for target in TARGETS:
        m=bundle['models'][target]
        p=detector.calibrated_predict(m['model'],m['calibrator'],X)
        a=detector.sustained(p,m['threshold'],bundle['consecutive'])
        result[target]={'probability_max_abs_difference':float(np.max(np.abs(p-probs[target]))),
                        'alert_mismatches':int(np.count_nonzero(a!=alarms[target]))}
        np.testing.assert_allclose(p,probs[target],rtol=1e-9,atol=1e-9)
        if np.any(a!=alarms[target]): raise AssertionError(f'{target}: offline/online alert mismatch')
    return result


def run(args, monitor=None):
    import mujoco as mj
    path=locate_model(args.detector,args.dataset)
    print(f'Loading trusted detector bundle: {path}',flush=True)
    bundle=joblib.load(path)
    online=OnlineDetector(bundle)
    model=mj.MjModel.from_xml_path(str(ROOT/'delta_closed.xml'))
    dt=float(model.opt.timestep); stride=int(round(online.dt/dt))
    if stride<1 or not np.isclose(stride*dt,online.dt): raise ValueError('Detector rate is incompatible with physics.')
    print('Precomputing nominal reference...',flush=True)
    pre=mc.precompute(dt)
    t,xyz,q,vel,q0,phase,ik_error=pre
    max_steps=len(t)+int(round(args.max_extra_time/dt))
    selected=getattr(args,'scenario_row',None)
    if selected is not None:
        start,length,refs,env=replay_environment(selected,pre,dt,max_steps)
        scenario={'trial_id':selected['trial_id'],'split':selected['split'],'condition':selected['condition'],'permutation':selected['permutation'],'start_s':float(t[start]),'duration_s':length*dt,'seed':int(selected['seed']),'scenario_id':args.scenario,'catalog_first_fault_probability':selected['first_fault_probability'],'catalog_first_active_probability':selected['first_active_probability']}
    else:
        start=int(round(args.start/dt)); length=int(round(args.duration/dt))
        if not 1<=start<start+length<=len(t): raise ValueError('Invalid scenario interval.')
        refs=mc.reference(q,vel,start,length,args.permutation)
        zeros=np.zeros((max_steps,3))
        env=(zeros,zeros,zeros,zeros,{'disturbance':'none','cartesian_noise_mm':0,'encoder_noise_mrad':0,'velocity_noise_rad_s':0,'environment_clock':'elapsed simulation time'})
        scenario={'trial_id':None,'permutation':args.permutation,'start_s':float(t[start]),'duration_s':length*dt,'scenario_id':'CUSTOM'}
    qo,vo,active,offset=refs
    if np.min(qo)<mc.q_min or np.max(qo)>mc.q_max: raise ValueError('Reference outside model bounds.')
    force,xyz_noise,q_noise,v_noise,env_meta=env
    data=mj.MjData(model)
    qadr=[int(model.jnt_qposadr[mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,f'motor{i}')]) for i in (1,2,3)]
    vadr=[int(model.jnt_dofadr[mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,f'motor{i}')]) for i in (1,2,3)]
    ee=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,'platform')
    def control(qr,vr):
        return np.clip(mc.KP*(qr-data.qpos[qadr])+mc.KD*(vr-data.qvel[vadr]),-mc.TORQUE_LIMIT,mc.TORQUE_LIMIT)
    # Match the training environment's one-second settling exactly.
    for _ in range(int(round(1/dt))):
        data.ctrl[:]=control(q0,0); mj.mj_step(model,data)
    mj.mj_forward(model,data)
    obs_rows=[]; features=[]; probs={x:[] for x in TARGETS}; alarms={x:[] for x in TARGETS}
    sample_indices=[]; true_error=[]; all_error=[]; infer_ms=[]; deadline_lag=[]; prev_alert={x:False for x in TARGETS}
    render_stride=max(1,int(round(.02/dt)))
    # GUI runs on the main thread; physics and inference use a private worker.
    # No GLFW or OpenGL context is needed by the projected Qt robot view.
    context=nullcontext(None)
    if monitor is not None:
        body_ids=[mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,f'upper{i}') for i in (1,2,3)]
        site_ids=[[mj.mj_name2id(model,mj.mjtObj.mjOBJ_SITE,name) for name in
                   (f'elbow{i}',f'fore{i}_top',f'fore{i}_bottom',f'p{i}')] for i in (1,2,3)]
        if min(body_ids+[j for row in site_ids for j in row])<0:
            raise ValueError('Robot visualization requires the original delta_closed.xml names.')
        monitor.send(('ready',{'thresholds':{z:float(bundle['models'][z]['threshold']) for z in TARGETS},
                               'duration':len(t)*dt,'detector_hz':1/online.dt}))
    # Attack schedule remains tied to task progress, as in V5. The local
    # synthetic command source is separate from the operator's recovery logic.
    manager=ExecutionManager(dt, q0, args.recovery_ramp, args.recovery_timeout)
    records=[]; labels_rows=[]; events=[]; commands=[]; steps=0; k=0
    previous_task=-1; last_exec_q=q0.copy(); fault_offset=np.zeros(3)
    order=mc.PERMUTATIONS[scenario['permutation']]
    max_steps=len(t)+int(round(args.max_extra_time/dt))
    first_alert_wall=None; episode_alert_wall=None; alert_event_id=0; alert_pending=False
    window=DecisionWindow(args.human_window)
    pause_steps=0; recovery_steps=0; outcome='time_limit'
    wall_start=time.perf_counter()
    def log(event, **details):
        events.append(dict(event=event,simulation_time_s=steps*dt,task_time_s=k*dt,
                           wall_time_s=time.perf_counter()-wall_start,state=manager.state,**details))
    advisor=Advisor(args.ai,args.model,args.ai_timeout,args.mock_delay)
    ai_history=deque(maxlen=50); ai_events=[]; ai_display=None; ai_asked=set()
    def ai_status(status, text, **extra):
        if monitor is not None: monitor.send(('ai',dict(status=status,text=text,**extra)))
    def public_request(request):
        return {a:b for a,b in request.items() if a!='submitted_monotonic'}
    def invalidate_advice(reason):
        nonlocal ai_display
        if ai_display is not None:
            ai_events.append(dict(event='recommendation_invalidated',request_id=ai_display['request_id'],simulation_time_s=steps*dt,reason=reason))
            closed=ai_display['answer']; ai_display=None
            ai_status('inactive',f"Last recommendation: {closed['action']} — {closed['explanation']} | Closed: {reason}")
    policy=Policy(ai_expected_s=args.ai_expected, human_expected_s=args.human_expected, ai_deadline_s=args.decision_deadline,
                  review_mm=args.review_mm, fallback_mm=args.fallback_mm, guard_mm=args.guard_mm, hold_s=args.hold_s)
    mode=args.authority; owner='MONITORING'; evidence=None; pause_at=None; allocation_events=[]; owner_since=time.perf_counter()
    def assign(new,reason):
        nonlocal owner, owner_since
        allocation_events.append(dict(simulation_time_s=steps*dt,task_time_s=k*dt,wall_time_s=time.perf_counter()-wall_start,
                                      episode_id=alert_event_id,previous_authority=owner,authority=new,reason=reason,**(evidence or {})))
        owner=new; owner_since=time.perf_counter()
        if new=='HUMAN': window.assign_human(owner_since)
    def close_episode(reason, result):
        nonlocal alert_pending
        if not alert_pending: return
        log('decision_closed',alert_episode_id=alert_event_id,decision_outcome=result,
            closing_authority=owner,reason=reason,
            episode_duration_ms=(time.perf_counter()-episode_alert_wall)*1000,
            **(evidence or {}))
        alert_pending=False; window.close()
        invalidate_advice(reason)
        if advisor.pending is not None: advisor.pending['invalidated']=True
    def fallback(reason):
        if mode=='ai-only':
            assign('FALLBACK',reason); commands.append((policy.fallback(evidence),time.perf_counter(),'fallback'))
        else:
            assign('HUMAN',reason); ai_status('unavailable',reason+' — human decision required.')
    log('trial_started',condition=mode)
    while k<len(t) and steps<max_steps:
        if monitor is not None and monitor.stop.is_set(): outcome='operator_ended'; break
        sim=steps*dt; j=min(k,len(t)-1)
        if manager.state=='PAUSED' and pause_at is not None and sim-pause_at+1e-9>=policy.hold_s:
            commands.append(('RECOVER',time.perf_counter(),'recovery_protocol')); pause_at=None
        # Strict wall-clock decision deadline, independent of the network read timeout.
        if owner=='AI_PENDING' and advisor.pending is not None and not advisor.pending.get('deadline_expired',False) and time.perf_counter()-advisor.pending['submitted_monotonic']>=policy.ai_deadline_s:
            advisor.pending['deadline_expired']=True; advisor.pending['invalidated']=True
            ai_events.append(dict(event='decision_deadline',**public_request(advisor.pending),simulation_time_s=sim))
            fallback('AI decision deadline exceeded')
        if monitor is not None:
            while True:
                try: commands.append(monitor.commands.get_nowait())
                except queue.Empty: break
        observed_q=data.qpos[qadr]+q_noise[steps]
        observed_v=data.qvel[vadr]+v_noise[steps]
        observed_xyz=data.xpos[ee].copy()+xyz_noise[steps]
        for command in commands:
            action,clicked,source=command[:3]
            token=command[3] if len(command)>3 else None
            old=manager.state
            prior_owner=owner
            manual=(source=='human' and mode=='human-only' and owner=='MONITORING' and not alert_pending and token is None and clicked>=owner_since)
            human_episode=(source=='human' and owner=='HUMAN' and alert_pending and window.accepts_human(clicked,owner_since,token))
            permitted=((manual or human_episode) and old=='RUNNING' and action in ('PAUSE','CONTINUE')) or (source=='ai' and owner=='AI' and alert_pending) or (source=='fallback' and owner=='FALLBACK' and alert_pending) or (source=='guard' and manager.state=='RUNNING' and action=='PAUSE') or (source=='recovery_protocol' and action=='RECOVER')
            accepted=bool(permitted and manager.request(action,observed_q,q[j],sim))
            if accepted and action=='PAUSE': pause_at=sim
            if accepted and action=='RECOVER': pause_at=None
            latency=(clicked-first_alert_wall)*1000 if first_alert_wall is not None else None
            log('operator_command',command=action,source=source,accepted=accepted,
                previous_state=old,authority_at_execution='HUMAN' if manual else prior_owner,click_wall_s=clicked-wall_start,decision_context='manual_monitoring' if manual else 'alert_episode' if alert_pending else 'other',
                response_from_authority_assignment_ms=(max(0.,(clicked-owner_since)*1000) if source=='human' and prior_owner=='HUMAN' and accepted else None),
                input_to_execution_ms=max(0.,(time.perf_counter()-clicked)*1000),
                response_to_first_alert_ms=latency if latency is None or latency>=0 else None,
                response_to_alert_episode_ms=((clicked-episode_alert_wall)*1000 if alert_pending and episode_alert_wall is not None and clicked>=episode_alert_wall else None),
                alert_episode_id=alert_event_id if alert_pending else None,**(evidence or {}))
            if accepted and action in ('PAUSE','CONTINUE','RECOVER'):
                if ai_display is not None and action in ('PAUSE','CONTINUE') and source=='human':
                    ai_events.append(dict(event='operator_decision_after_advice',request_id=ai_display['request_id'],simulation_time_s=sim,source=source,action=action,agrees=action==ai_display['answer']['action'],response_from_availability_ms=max(0.,(clicked-ai_display['available_monotonic'])*1000) if clicked>=ai_display['available_monotonic'] else None,clicked_after_availability=clicked>=ai_display['available_monotonic']))
                if action in ('PAUSE','CONTINUE'):
                    close_episode(source+' executed '+action, 'guard_override' if source=='guard' else source.lower()+'_'+action.lower())
                    if action=='PAUSE' or not manual:
                        assign('RECOVERY' if action=='PAUSE' else 'MONITORING',source+' executed '+action)
                invalidate_advice('operator command')
                if advisor.pending is not None: advisor.pending['invalidated']=True
        commands.clear()
        if owner=='HUMAN' and window.human_expired(time.perf_counter()):
            close_episode('human response window expired; task continues without explicit decision','human_no_response_timeout')
            assign('MONITORING','human response window expired')
            ai_status('inactive','Decision window expired — no human response recorded; monitoring continues.')
        state=manager.state
        if state=='RUNNING':
            # Apply the same synthetic reference increments as V5 when task advances.
            if previous_task<0:
                last_exec_q=q[j].copy()
            elif j!=previous_task:
                last_exec_q=last_exec_q+(qo[j]-qo[previous_task])
                fault_offset=last_exec_q-q[j]
            previous_task=j
            qr=last_exec_q.copy(); vr=vo[j].copy()
        else:
            qr,vr=manager.reference(sim)
        if np.any(qr<mc.q_min) or np.any(qr>mc.q_max):
            outcome='reference_out_of_bounds'; log(outcome); break
        data.xfrc_applied[ee,:3]=force[steps]
        data.ctrl[:]=control(qr,vr)
        actual=data.xpos[ee].copy(); err=float(np.linalg.norm(actual-xyz[j])*1000)
        if not np.isfinite(err) or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all(): raise RuntimeError('Invalid physics state.')
        all_error.append(err)
        if steps%stride==0:
            sample={'time_s':sim,'phase_id':phase[j],'xyz_des_m':xyz[j],
                    'xyz_observed_m':observed_xyz,'q_des_rad':q[j],
                    'q_observed_rad':observed_q,'qdot_des_rad_s':vel[j] if state=='RUNNING' else np.zeros(3),
                    'qdot_observed_rad_s':observed_v}
            tic=time.perf_counter(); x,p,a=online.update(sample); infer_ms.append((time.perf_counter()-tic)*1000)
            valid=state=='RUNNING' and sim>=manager.advisory_until
            obs_rows.append(sample); features.append(x); true_error.append(err)
            for target in TARGETS: probs[target].append(p[target]); alarms[target].append(a[target])
            obs_err=float(np.linalg.norm(observed_xyz-xyz[j])*1000)
            joint_err=float(np.linalg.norm(observed_q-q[j]))
            joint_speed=float(np.linalg.norm(observed_v))
            records.append(dict(simulation_time_s=sim,task_time_s=j*dt,wall_time_s=time.perf_counter()-wall_start,
                                state=state,detector_in_domain=valid,phase=mc.PHASES[int(phase[j])],observed_error_mm=obs_err,
                                observed_joint_error_rad=joint_err,observed_joint_speed_rad_s=joint_speed,inference_ms=infer_ms[-1],
                                **{z+'_probability':p[z] for z in TARGETS},**{z+'_alert':int(a[z]) for z in TARGETS}))
            labels_rows.append(dict(simulation_time_s=sim,task_time_s=j*dt,active_topa=int(active[j]),
                unresolved_reference_fault=int(np.linalg.norm(fault_offset)>mc.FAULT_TOL_RAD),true_tracking_error_mm=err,
                reference_offset_rad=fault_offset.copy()))
            eligible=valid and any(a.values())
            ai_history.append({'simulation_time_s':sim,'error_mm':obs_err,'active_probability':p[TARGETS[0]],'fault_probability':p[TARGETS[1]]})
            history=list(ai_history); first=history[0]; elapsed=sim-first['simulation_time_s']
            growth=(obs_err-first['error_mm'])/elapsed if elapsed>0 else 0.
            evidence=policy.evidence(p[TARGETS[1]],obs_err,growth)
            evidence.update(active_probability=float(p[TARGETS[0]]),evidence_simulation_time_s=sim,confirmed_active_alert=bool(a[TARGETS[0]]),confirmed_fault_alert=bool(a[TARGETS[1]]))
            if window.observe(eligible,time.perf_counter(),evidence):
                episode_alert_wall=window.alert_at
                if first_alert_wall is None: first_alert_wall=episode_alert_wall
                alert_event_id=window.episode_id; alert_pending=True
                log('detector_alert',alert_episode_id=alert_event_id,**evidence)
                decision,reason=policy.allocate(mode,evidence); assign(decision,reason)
                if decision=='HUMAN': ai_status('human','Human decision required: '+reason)
            # A cleared raw detector alert does not cancel a latched decision.
            # The live probabilities keep updating, independently of the latch.
            if not valid and alert_pending:
                close_episode('detector outside validated domain','advisory_cancelled')
                assign('MONITORING','detector outside validated domain')
            # Identical deviation guard in every condition. Independent of the classifier.
            if state=='RUNNING' and obs_err>=policy.guard_mm:
                close_episode('common observed-deviation guard','guard_override')
                assign('GUARD','common observed-deviation guard'); ai_status('guard','Common deviation guard: protective pause.'); commands.append(('PAUSE',time.perf_counter(),'guard'))
                if advisor.pending is not None: advisor.pending['invalidated']=True
            returned=advisor.poll()
            if returned:
                request,result=returned
                stale=(request.get('invalidated',False) or not valid or not alert_pending or owner!='AI_PENDING' or request['episode_id']!=alert_event_id or time.perf_counter()-request['submitted_monotonic']>=policy.ai_deadline_s)
                item=dict(event='response',**public_request(request),**{a:b for a,b in result.items() if a not in ('request_id','finished_monotonic')},simulation_time_s=sim,stale=bool(stale),available=bool(result['status']=='ok' and not stale))
                ai_events.append(item)
                if result['status']=='ok' and not stale:
                    ai_display={**result,'available_monotonic':time.perf_counter()}
                    answer=result['answer']; destination=policy.response_owner(mode,answer)
                    assign(destination,'validated AI recommendation' if destination=='AI' else 'static review' if mode=='static-shared' else 'AI requested human review')
                    ai_status('available',f"{answer['action']} — {answer['explanation']} | API {result['api_latency_ms']:.0f} ms | Final authority: {destination}")
                    if destination=='AI': commands.append((answer['action'],time.perf_counter(),'ai'))
                elif not stale:
                    fallback('AI error: '+result.get('error','unknown'))
                elif owner=='AI_PENDING' and alert_pending and request['episode_id']==alert_event_id:
                    fallback('AI response expired or superseded')
            if valid and alert_pending and owner=='AI_PENDING' and alert_event_id not in ai_asked:
                if advisor.pending is not None:
                    fallback('Previous API worker still busy')
                else:
                    snapshot={'simulation_time_s':sim,'task_time_s':j*dt,'phase':mc.PHASES[int(phase[j])],'robot_state':state,'active_probability':p[TARGETS[0]],'fault_probability':p[TARGETS[1]],'confirmed_active_alert':bool(a[TARGETS[0]]),'confirmed_fault_alert':bool(a[TARGETS[1]]),'tracking_error_mm':obs_err,'joint_error_rad':joint_err,'joint_speed_rad_s':joint_speed,'error_growth_mm_s':growth,'recent_history':history[::5]+[history[-1]] if len(history)>1 else history,'projected_deviation':evidence,'initial_alert_evidence':window.initial_evidence}
                    request=advisor.submit(snapshot,alert_event_id,sim)
                    if request:
                        ai_asked.add(alert_event_id); ai_events.append(dict(event='request',**public_request(request),simulation_time_s=sim))
                        ai_status('pending',f'{args.ai.upper()} recommendation pending — decision deadline {policy.ai_deadline_s:.1f} s.')
            records[-1].update(authority=owner,decision_pending=alert_pending,decision_episode_id=alert_event_id if alert_pending else None,human_window_remaining_s=max(0.,window.human_deadline-time.perf_counter()) if owner=='HUMAN' and window.human_deadline is not None else None,**{key:evidence[key] for key in ('risk_ai_mm','risk_human_mm','projected_ai_mm','projected_human_mm')})
            if monitor is not None:
                monitor.send(('sample',{'time':sim,'task_time':j*dt,'state':state,'valid':valid,
                    'phase':mc.PHASES[int(phase[j])],'prob':[p[z] for z in TARGETS],'alerts':[bool(a[z]) for z in TARGETS],
                    'error':obs_err,'inference_ms':infer_ms[-1],'base':data.xpos[body_ids].copy(),
                    'sites':data.site_xpos[np.array(site_ids)].copy(),'platform':actual.copy(),'desired':xyz[j].copy(),
                    'observed':observed_xyz.copy(),'verification_count':manager.good_count,'authority':owner,'decision_pending':alert_pending,'episode_id':alert_event_id if alert_pending else None,'initial_alert':window.initial_evidence if alert_pending else None,'human_remaining_s':max(0.,window.human_deadline-time.perf_counter()) if owner=='HUMAN' and window.human_deadline is not None else None,'risk':evidence['risk_ai_mm']}))
            result=manager.verify(sim,obs_err,joint_err,joint_speed,observed_q)
            if result=='success':
                # Trusted planner reference is reloaded locally. No attack label,
                # injected offset, or true Cartesian error is used to decide success.
                last_exec_q=q[j].copy(); previous_task=j; fault_offset=np.zeros(3)
                log('recovery_verified'); close_episode('recovery verified','recovery_cancelled'); assign('MONITORING','recovery verified')
            elif result=='failed':
                log('recovery_failed'); outcome='recovery_failed'; break
        mj.mj_step(model,data); mj.mj_forward(model,data)
        if state=='RUNNING': k+=1
        elif state=='PAUSED': pause_steps+=1
        else: recovery_steps+=1
        steps+=1
        if monitor is not None and (steps%render_stride==0 or k==len(t)):
            slack=wall_start+steps*dt-time.perf_counter(); deadline_lag.append(max(0,-slack)*1000)
            if slack>0: time.sleep(slack)
    if k==len(t): outcome='completed'
    if alert_pending:
        close_episode('trial ended before decision', 'human_no_response_trial_end' if owner=='HUMAN' else 'ai_unresolved_trial_end')
        assign('MONITORING','trial ended')
    wall_duration=time.perf_counter()-wall_start; log('trial_finished',outcome=outcome)
    if advisor.pending is not None:
        ai_events.append(dict(event='pending_at_trial_end',**public_request(advisor.pending),simulation_time_s=steps*dt))
    if not obs_rows: return None
    if monitor is not None: monitor.send(('saving',None))
    obs={key:np.asarray([row[key] for row in obs_rows]) for key in detector.KEYS}
    probs={key:np.asarray(value) for key,value in probs.items()}; alarms={key:np.asarray(value) for key,value in alarms.items()}
    check=parity(obs,np.asarray(features),probs,alarms,bundle)
    out=Path(args.run_directory)  # reserved by the dashboard before simulation starts
    np.savez_compressed(out/'observations.npz',**obs)
    labels={key:np.asarray([r[key] for r in labels_rows]) for key in labels_rows[0]}
    np.savez_compressed(out/'evaluation_labels.npz',**labels)
    pd.DataFrame([{a:b for a,b in r.items() if a!='reference_offset_rad'} for r in labels_rows]).to_csv(out/'evaluation_labels.csv',index=False)
    df=pd.DataFrame(records); df.to_csv(out/'live_predictions.csv',index=False)
    pd.DataFrame(events).to_csv(out/'operator_events.csv',index=False)
    pd.DataFrame(allocation_events if allocation_events else [],columns=None if allocation_events else ['simulation_time_s','task_time_s','wall_time_s','episode_id','previous_authority','authority','reason','fault_probability','active_probability','error_mm','evidence_simulation_time_s']).to_csv(out/'authority_events.csv',index=False)
    (out/'policy_config.json').write_text(json.dumps(asdict(policy),indent=2)+'\n')
    (out/'ai_events.jsonl').write_text(''.join(json.dumps(e,allow_nan=False)+'\n' for e in ai_events))
    responses=[e for e in ai_events if e['event']=='response']
    (out/'ai_config.json').write_text(json.dumps({'backend':args.ai,'model':args.model,'prompt_version':PROMPT_VERSION,'prompt':PROMPT,'response_schema':SCHEMA,'timeout_s':args.ai_timeout,'decision_deadline_s':args.decision_deadline,'human_window_s':args.human_window,'protocol_version':'10.1','mock_delay_s':args.mock_delay},indent=2)+'\n')
    report={'completed':outcome=='completed','outcome':outcome,'authority':mode,'scripted_demo':False,'policy':asdict(policy),'recovery_protocol':'automatic after common hold interval; verified trusted reference restoration','authority_transitions':len(allocation_events),'human_decisions':sum(e['event']=='operator_command' and e.get('source')=='human' and e.get('accepted') for e in events),'ai_decisions':sum(e['event']=='operator_command' and e.get('source')=='ai' and e.get('accepted') for e in events),'fallback_decisions':sum(e['event']=='operator_command' and e.get('source')=='fallback' and e.get('accepted') for e in events),'guard_pauses':sum(e['event']=='operator_command' and e.get('source')=='guard' and e.get('accepted') for e in events),'ai_deadline_misses':sum(e['event']=='decision_deadline' for e in ai_events),
            'ai_backend':args.ai,'ai_model':args.model if args.ai=='gemini' else args.ai,'ai_requests':sum(e['event']=='request' for e in ai_events),'ai_responses':len(responses),'ai_available_responses':sum(e['available'] for e in responses),'ai_stale_responses':sum(e['stale'] for e in responses),'ai_errors':sum(e['status']=='error' for e in responses),'ai_pending_at_end':sum(e['event']=='pending_at_trial_end' for e in ai_events),'ai_api_latency_ms_median':float(np.median([e['api_latency_ms'] for e in responses])) if responses else None,
            'physics_steps':steps,'observations':len(df),'physics_hz':1/dt,'detector_hz':1/online.dt,
            'simulation_duration_s':steps*dt,'task_duration_s':k*dt,'wall_duration_s':wall_duration,
            'real_time_factor':steps*dt/wall_duration,'paused_duration_s':pause_steps*dt,'recovery_duration_s':recovery_steps*dt,
            'rms_true_error_mm':float(np.sqrt(np.mean(np.square(all_error)))),'peak_true_error_mm':float(np.max(all_error)),
            'rms_running_error_mm':float(np.sqrt(np.mean(np.square(np.asarray(true_error)[df.state=='RUNNING'])))) if (df.state=='RUNNING').any() else None,
            'inference_ms_median':float(np.median(infer_ms)), 'inference_ms_p95':float(np.percentile(infer_ms,95)),
            'inference_over_sample_period_count':int(np.sum(np.asarray(infer_ms)>online.dt*1000)),
            'max_render_deadline_lag_ms':max(deadline_lag,default=None),'ik_residual_m':ik_error,
            'online_offline_parity':check,'scenario':scenario,'environment':env_meta,
            'operator_commands':sum(e['event']=='operator_command' and e.get('source')=='human' for e in events),'total_execution_commands':sum(e['event']=='operator_command' for e in events),
            'verified_recoveries':sum(e['event']=='recovery_verified' for e in events),
            'failed_recoveries':sum(e['event']=='recovery_failed' for e in events),
            'advisory_samples':int((~df.detector_in_domain).sum()),
            'recovery_configuration':{'ramp_s':args.recovery_ramp,'timeout_s':args.recovery_timeout,'cartesian_mm':5.,'joint_rad':.025,'joint_speed_rad_s':.05,'consecutive_samples':20,'post_resume_advisory_s':1.},
            'detector_domain_note':'Heuristic advisory mask only; post-recovery probabilities have not been recalibrated.',
            'attack_clock':'task time (frozen during pause/recovery)','detector_path':str(path),
            'detector_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'mujoco_version':mj.__version__}
    first_event=next((e for e in events if e['event']=='detector_alert'),None)
    first_assignment=next((e for e in allocation_events if e['episode_id']==1 and e['authority'] in ('HUMAN','AI_PENDING')),None)
    report.update(first_alert_s=first_event['simulation_time_s'] if first_event else None,
                  first_active_probability=first_event['active_probability'] if first_event else None,
                  first_fault_probability=first_event['fault_probability'] if first_event else None,
                  first_error_mm=first_event['error_mm'] if first_event else None,
                  first_owner=first_assignment['authority'] if first_assignment else None,
                  first_reason=first_assignment['reason'] if first_assignment else None,
                  peak_active_probability=float(probs[TARGETS[0]].max()),peak_fault_probability=float(probs[TARGETS[1]].max()),
                  catalog_expected_first_fault_probability=scenario.get('catalog_first_fault_probability'),
                  catalog_expected_first_active_probability=scenario.get('catalog_first_active_probability'),
                  environment_clock='elapsed simulation time')
    decision_rows=[e for e in events if e['event']=='decision_closed']
    human_actions=[e for e in events if e['event']=='operator_command' and e.get('accepted') and e.get('source')=='human']
    report.update(protocol_version='10.1',human_window_s=args.human_window,
                  decision_episodes=sum(e['event']=='detector_alert' for e in events),
                  human_continue_decisions=sum(e['command']=='CONTINUE' for e in human_actions),
                  human_pause_decisions=sum(e['command']=='PAUSE' for e in human_actions),
                  human_manual_decisions=sum(e.get('decision_context')=='manual_monitoring' for e in human_actions),
                  human_no_response_timeouts=sum(e['decision_outcome']=='human_no_response_timeout' for e in decision_rows),
                  human_no_response_trial_end=sum(e['decision_outcome']=='human_no_response_trial_end' for e in decision_rows),
                  ai_unresolved_trial_end=sum(e['decision_outcome']=='ai_unresolved_trial_end' for e in decision_rows))
    pd.DataFrame(decision_rows,columns=None if decision_rows else ['event','simulation_time_s','task_time_s','wall_time_s','alert_episode_id','decision_outcome','closing_authority','reason']).to_csv(out/'decision_events.csv',index=False)
    report['experiment']=json.loads((out/'experiment_metadata.json').read_text())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    fig,axes=plt.subplots(4,1,figsize=(11,9),sharex=True); ts=df.simulation_time_s.to_numpy()
    for ax,target,title in zip(axes[:2],TARGETS,('Active TOPA probability','Unresolved reference fault probability')):
        ax.plot(ts,probs[target],label='Online probability'); threshold=bundle['models'][target]['threshold']
        if np.isfinite(threshold): ax.axhline(threshold,ls='--',label='Alert threshold')
        ax.fill_between(ts,0,1,where=~df.detector_in_domain.to_numpy(),alpha=.15,step='post',label='Advisory / intervention')
        ax.set(ylabel='Probability',ylim=(-.02,1.02),title=title); ax.legend(loc='upper right',fontsize=8)
    axes[2].plot(ts,df.observed_error_mm,label='Observed error'); axes[2].set(ylabel='Error (mm)'); axes[2].legend()
    axes[3].plot(ts,df.task_time_s,label='Task clock'); axes[3].plot(ts,ts,ls='--',label='Simulation clock'); axes[3].set(xlabel='Simulation time (s)',ylabel='Time (s)'); axes[3].legend()
    for ax in axes:
        ax.grid(alpha=.2)
        for e in events:
            if e['event']=='operator_command' and e['accepted'] and e['command'] in ('PAUSE','RECOVER'): ax.axvline(e['simulation_time_s'],color='gray',alpha=.55,ls=':')
            if e['event']=='recovery_verified': ax.axvline(e['simulation_time_s'],color='green',alpha=.55,ls=':')
    fig.tight_layout(); fig.savefig(out/'live_probabilities.png',dpi=160); plt.close(fig)
    print(json.dumps(report,indent=2,allow_nan=False)); print(f'Saved to {out}',flush=True)
    return out


class ExecutionManager:
    """Local simulator only. Human commands, measured-state verification."""
    def __init__(self,dt,q0,ramp,timeout):
        self.dt=dt; self.state='RUNNING'; self.hold=np.asarray(q0).copy(); self.target=self.hold.copy()
        self.ramp=ramp; self.timeout=timeout; self.started=0.; self.good_count=0; self.advisory_until=0.
    def request(self,action,measured_q,trusted_q,sim):
        if action=='REQUEST_CONTROL': return True  # human already owns authority
        if action=='CONTINUE': return self.state=='RUNNING'
        if action=='PAUSE' and self.state in ('RUNNING','RECOVERING','VERIFYING'):
            self.hold=np.asarray(measured_q).copy(); self.state='PAUSED'; self.good_count=0; return True
        if action=='RECOVER' and self.state=='PAUSED':
            self.hold=np.asarray(measured_q).copy(); self.target=np.asarray(trusted_q).copy(); self.started=sim
            self.state='RECOVERING'; self.good_count=0; return True
        return False
    def reference(self,sim):
        if self.state=='PAUSED': return self.hold.copy(),np.zeros(3)
        u=float(np.clip((sim-self.started)/self.ramp,0.,1.)); w=10*u**3-15*u**4+6*u**5
        wd=(30*u**2-60*u**3+30*u**4)/self.ramp
        return self.hold+w*(self.target-self.hold),wd*(self.target-self.hold)
    def verify(self,sim,cart_mm,joint_rad,speed,measured_q):
        if self.state not in ('RECOVERING','VERIFYING'): return None
        if sim-self.started>=self.timeout:
            self.state='PAUSED'; self.hold=np.asarray(measured_q).copy(); self.good_count=0; return 'failed'
        if sim-self.started+1e-9<self.ramp: return None
        self.state='VERIFYING'
        good=cart_mm<=5. and joint_rad<=.025 and speed<=.05
        self.good_count=self.good_count+1 if good else 0
        if self.good_count>=20:
            self.state='RUNNING'; self.advisory_until=sim+1.; return 'success'
        return None


class Monitor:
    """Thread-safe observation and human command queues."""
    def __init__(self):
        self.messages=queue.SimpleQueue()
        self.commands=queue.SimpleQueue()
        self.stop=threading.Event()
    def send(self,message):
        self.messages.put(message)


def launch_dashboard(args):
    # Import GUI dependencies only for GUI mode.
    from PySide6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg
    pg.setConfigOptions(antialias=True,background='#ffffff',foreground='#334155')
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setStyle('Fusion')
    app.setStyleSheet('''
      QWidget {background:#f1f5f9;color:#17263a;font-size:13px;}
      QFrame#panel {background:white;border:1px solid #dbe4ed;border-radius:9px;}
      QFrame#panel QLabel {background:transparent;}
      QLabel#heading {font-size:25px;font-weight:700;}
      QLabel#section {font-size:15px;font-weight:650;}
      QLabel#value {font-size:25px;font-weight:700;}
      QLabel#muted {color:#526477;}
      QPushButton {background:#126c73;color:white;border:0;border-radius:6px;padding:9px 14px;font-weight:600;}
      QPushButton:disabled {background:#e2e8f0;color:#8291a3;}
      QPushButton#secondary {background:#e2e8f0;color:#334155;}
      QPushButton#secondary:disabled {color:#94a3b8;}
      QProgressBar {background:#e5eaf0;border:0;border-radius:4px;min-height:8px;max-height:8px;}
      QProgressBar::chunk {background:#0d9488;border-radius:4px;}
    ''')

    class RobotView(QtWidgets.QWidget):
        """Orthographic 3-D projection of actual MuJoCo geometry, no GL context."""
        def __init__(self):
            super().__init__(); self.setMinimumSize(360,300)
            self.setToolTip('Drag to rotate the camera; scroll to zoom. Double-click to reset view.')
            self.sample=None; self.history=[]; self.az=-.70; self.el=.42; self.zoom=1.; self.last=None
        def reset(self):
            self.sample=None; self.history=[]; self.update()
        def mousePressEvent(self,event):
            if event.button()==QtCore.Qt.MouseButton.LeftButton: self.last=event.position()
        def mouseReleaseEvent(self,event): self.last=None
        def mouseMoveEvent(self,event):
            if self.last is not None:
                d=event.position()-self.last; self.last=event.position()
                self.az+=d.x()*.008; self.el=float(np.clip(self.el+d.y()*.006,-.15,1.35)); self.update()
        def mouseDoubleClickEvent(self,event):
            self.az=-.70; self.el=.42; self.zoom=1.; self.update()
        def wheelEvent(self,event):
            self.zoom=float(np.clip(self.zoom*np.exp(event.angleDelta().y()/1200),.65,2.2)); self.update()
        def paintEvent(self,event):
            painter=QtGui.QPainter(self); painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.fillRect(self.rect(),QtGui.QColor('#f8fafc'))
            w,h=self.width(),self.height(); scale=min(w/.95,h/.91)*.88*self.zoom
            ca,sa=np.cos(self.az),np.sin(self.az); ce,se=np.cos(self.el),np.sin(self.el)
            def proj(p):
                x,y,z=np.asarray(p)-[0,0,.40]; u=ca*x-sa*y; v=sa*x+ca*y
                return QtCore.QPointF(w*.5+scale*u,h*.50-scale*(ce*z-se*v))
            def line(a,b,color,width=1,style=None):
                pen=QtGui.QPen(QtGui.QColor(color)); pen.setWidthF(float(width)); pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
                if style is not None: pen.setStyle(style)
                painter.setPen(pen); painter.drawLine(proj(a),proj(b))
            def circle(p,color,r):
                painter.setPen(QtCore.Qt.PenStyle.NoPen); painter.setBrush(QtGui.QColor(color)); painter.drawEllipse(proj(p),r,r)
            def disk(center,r,color):
                pts=[proj(np.asarray(center)+[r*np.cos(a),r*np.sin(a),0]) for a in np.linspace(0,2*np.pi,64,endpoint=False)]
                painter.setPen(QtGui.QPen(QtGui.QColor('#64748b'))); painter.setBrush(QtGui.QColor(color)); painter.drawPolygon(QtGui.QPolygonF(pts))
            def label(p,text,color='#475569'):
                painter.setPen(QtGui.QColor(color)); painter.drawText(proj(p)+QtCore.QPointF(5,-5),text)
            for a in np.linspace(-.35,.35,8):
                line([a,-.35,0],[a,.35,0],'#dfe7ef'); line([-.35,a,0],[.35,a,0],'#dfe7ef')
            for axis,p,col in [('X',[.25,0,0],'#b45309'),('Y',[0,.25,0],'#0f766e'),('Z',[0,0,.25],'#2563eb')]:
                line([0,0,0],p,col,1.5); label(p,axis,col)
            if self.sample is None:
                painter.setPen(QtGui.QColor('#64748b')); painter.drawText(self.rect(),QtCore.Qt.AlignmentFlag.AlignCenter,'Start a trial to view live robot motion'); return
            # Only elapsed desired and observed toolpaths; no attack schedule or labels.
            dash=QtCore.Qt.PenStyle.DashLine
            for i in range(1,len(self.history)):
                a,b=self.history[i-1],self.history[i]
                line(a[0],b[0],'#0d9488',1.5,dash); line(a[1],b[1],'#d97706',1.6)
            d=self.sample
            disk([0,0,.75],.15,'#cbd5e1')
            for i,(base,sites) in enumerate(zip(d['base'],d['sites'])):
                elbow,top,bottom,attach=sites
                line(base,elbow,'#b94c4c',10); line(top,bottom,'#334155',6)
                circle(base,'#475569',5); circle(elbow,'#334155',4); label(base,'ABC'[i])
            disk(d['platform'],.08,'#6089be')
            for sites in d['sites']: circle(sites[3],'#243b53',3)
            circle(d['desired'],'#0d9488',5); circle(d['observed'],'#d97706',4)
            line(d['desired'],d['observed'],'#d97706',2,dash)
            painter.setPen(QtGui.QColor('#64748b')); painter.drawText(12,20,'LIVE 3D PROJECTION  •  Drag to rotate / scroll to zoom')

    def title(text,kind='section'):
        x=QtWidgets.QLabel(text); x.setObjectName(kind); return x
    def panel():
        f=QtWidgets.QFrame(); f.setObjectName('panel'); layout=QtWidgets.QVBoxLayout(f)
        layout.setContentsMargins(12,10,12,10); layout.setSpacing(7); return f,layout
    class Dashboard(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__(); self.setWindowTitle('TOPA | Human–AI Defense Platform — V10.1')
            self.resize(1280,840); self.monitor=None; self.worker=None; self.close_pending=False
            self.samples=[]; self.last_frame=None; self.frame_intervals=[]; self.update_times=[]
            self.output=None; self.finished_status=None; self.reserved=None
            root=QtWidgets.QWidget(); self.setCentralWidget(root); outer=QtWidgets.QVBoxLayout(root)
            outer.setContentsMargins(16,12,16,12); outer.setSpacing(10)
            head=QtWidgets.QHBoxLayout(); brand=QtWidgets.QVBoxLayout()
            brand.addWidget(title('TOPA  /  Human–AI Defense Platform','heading'))
            brand.addWidget(title('V10.1   •   Experiment collection   •   '+args.ai.upper()+' backend','muted')); head.addLayout(brand,1)
            self.mode=QtWidgets.QComboBox(); self.mode.addItems(MODES); self.mode.setCurrentText(args.authority); head.addWidget(self.mode)
            self.status=title('READY','section'); head.addWidget(self.status)
            self.start=QtWidgets.QPushButton('Start trial'); self.start.clicked.connect(self.start_trial); head.addWidget(self.start)
            self.stop=QtWidgets.QPushButton('End trial'); self.stop.setObjectName('secondary'); self.stop.setEnabled(False); self.stop.clicked.connect(self.end_trial); head.addWidget(self.stop); outer.addLayout(head)
            self.setup,setup_layout=panel()
            fields=QtWidgets.QHBoxLayout()
            self.participant=QtWidgets.QLineEdit(args.participant); self.participant.setMaximumWidth(110)
            self.scenario=QtWidgets.QComboBox(); self.scenario.addItems([*study.SCENARIOS,'CUSTOM']); self.scenario.setCurrentText(args.scenario)
            self.repetition=QtWidgets.QSpinBox(); self.repetition.setRange(1,999); self.repetition.setValue(args.repetition)
            for name,widget in [('Participant ID',self.participant),('Scenario ID',self.scenario),('Repetition',self.repetition)]:
                fields.addWidget(title(name,'muted')); fields.addWidget(widget)
            fields.addStretch(1)
            study_button=QtWidgets.QPushButton('Open study folder'); study_button.setObjectName('secondary'); study_button.clicked.connect(self.open_study); fields.addWidget(study_button)
            setup_layout.addLayout(fields)
            self.destination=title('','muted'); self.destination.setWordWrap(True); setup_layout.addWidget(self.destination)
            outer.addWidget(self.setup)
            self.participant.textChanged.connect(self.preview); self.mode.currentTextChanged.connect(self.preview); self.scenario.currentTextChanged.connect(self.preview); self.repetition.valueChanged.connect(self.preview)
            self.preview()
            top=QtWidgets.QHBoxLayout(); top.setSpacing(10)
            self.values={}; self.bars={}; self.alerts={}
            for key,name in [('active','Active TOPA probability'),('fault','Unresolved fault probability'),('error','Tracking error'),('clock','Task time')]:
                f,l=panel(); l.addWidget(title(name,'muted')); self.values[key]=title('—','value'); l.addWidget(self.values[key])
                self.alerts[key]=title('Awaiting trial','muted'); l.addWidget(self.alerts[key]); self.bars[key]=QtWidgets.QProgressBar(); self.bars[key].setRange(0,1000); self.bars[key].setTextVisible(False)
                if key in ('active','fault','clock'): l.addWidget(self.bars[key]); self.bars[key].setValue(0)
                top.addWidget(f,1)
            outer.addLayout(top)
            split=QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            left,ll=panel(); ll.addWidget(title('Robot workspace')); self.view=RobotView(); ll.addWidget(self.view,1)
            ll.addWidget(title('Teal dashed: desired path   •   Amber: observed path   •   Blue: end-effector','muted'))
            split.addWidget(left)
            right,rl=panel(); rl.addWidget(title('Live detector evidence'))
            self.plots=[]; self.curves=[]; self.threshold_lines=[]
            for key,name,col in [('active','Active TOPA probability (%)','#b45309'),('fault','Unresolved fault probability (%)','#126c73'),('error','Observed tracking error (mm)','#475569')]:
                pw=pg.PlotWidget(); pw.setMinimumHeight(112); pw.setLabel('left',name); pw.showGrid(x=True,y=True,alpha=.16); pw.setMouseEnabled(x=False,y=False); pw.hideButtons(); pw.setXRange(0,14,padding=0)
                if key!='error':
                    pw.setYRange(0,100,padding=.03); ln=pg.InfiniteLine(angle=0,pen=pg.mkPen('#94a3b8',width=1,style=QtCore.Qt.PenStyle.DashLine)); pw.addItem(ln); ln.hide(); self.threshold_lines.append(ln)
                else: pw.setLabel('bottom','Simulation time (s)'); pw.setYRange(0,10,padding=0)
                self.plots.append(pw); self.curves.append(pw.plot(pen=pg.mkPen(col,width=2))); rl.addWidget(pw,1)
            split.addWidget(right); split.setStretchFactor(0,5); split.setStretchFactor(1,5); outer.addWidget(split,1)
            bottom=QtWidgets.QHBoxLayout(); f,l=panel(); l.addWidget(title('Decision support')); self.evidence=QtWidgets.QLabel('Awaiting trial.'); self.evidence.setWordWrap(True); l.addWidget(self.evidence); self.ai_label=QtWidgets.QLabel('AI: awaiting confirmed alert'); self.ai_label.setTextFormat(QtCore.Qt.TextFormat.PlainText); self.ai_label.setWordWrap(True); l.addWidget(self.ai_label); bottom.addWidget(f,1)
            f,l=panel(); l.addWidget(title('Human operator controls')); row=QtWidgets.QHBoxLayout()
            self.buttons={}
            for action,label in [('CONTINUE','CONTINUE'),('PAUSE','PAUSE')]:
                b=QtWidgets.QPushButton(label); b.setEnabled(False); b.clicked.connect(lambda checked=False,a=action:self.command(a)); row.addWidget(b); self.buttons[action]=b
            l.addLayout(row); self.exec_label=title('Authority — awaiting trial','muted'); l.addWidget(self.exec_label); bottom.addWidget(f,1); outer.addLayout(bottom)
            foot=QtWidgets.QHBoxLayout(); self.detail=title('Ready. No ground-truth labels are displayed.','muted'); self.detail.setWordWrap(True); foot.addWidget(self.detail,1)
            self.open_button=QtWidgets.QPushButton('Open results'); self.open_button.setObjectName('secondary'); self.open_button.setEnabled(False); self.open_button.clicked.connect(self.open_results); foot.addWidget(self.open_button); outer.addLayout(foot)
            self.timer=QtCore.QTimer(self); self.timer.setInterval(40); self.timer.timeout.connect(self.refresh); self.timer.start()
        def preview(self,*_):
            try:
                dest=study.parent(args.study_root,self.participant.text(),self.mode.currentText(),self.scenario.currentText(),self.repetition.value())
                self.destination.setText('Save destination: '+str(dest)+' / unique run folder')
            except ValueError as exc: self.destination.setText(str(exc))
        def open_study(self):
            try:
                args.study_root.mkdir(parents=True,exist_ok=True)
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(args.study_root)))
            except OSError as exc: QtWidgets.QMessageBox.warning(self,'Cannot open study folder',str(exc))
        def start_trial(self):
            if self.worker is not None and self.worker.is_alive(): return
            trial_args=copy(args); trial_args.authority=self.mode.currentText(); trial_args.ai='off' if trial_args.authority=='human-only' else args.ai
            sid=self.scenario.currentText()
            trial_args.scenario=sid
            trial_args.scenario_row=study.SCENARIOS.get(sid)
            if trial_args.scenario_row is not None:
                row=trial_args.scenario_row
                trial_args.permutation,trial_args.start,trial_args.duration=row['permutation'],float(row['matched_start_s']),float(row['matched_duration_s'])
            try:
                self.reserved=study.reserve(args.study_root,self.participant.text(),trial_args.authority,sid,self.repetition.value(),trial_args)
                trial_args.run_directory=self.reserved
            except (ValueError,OSError) as exc:
                QtWidgets.QMessageBox.warning(self,'Cannot start trial',str(exc)); return
            self.setup.hide()  # setup is experimenter-only; no scenario truth during the trial
            self.monitor=Monitor(); self.samples=[]; self.last_frame=None; self.frame_intervals=[]; self.update_times=[]; self.output=None; self.finished_status=None; self.duration=14.; self.thresholds=[None,None]
            self.ai_label.setText('AI: awaiting confirmed alert' if args.ai!='off' else 'AI disabled'); self.view.reset(); self.start.setEnabled(False); self.stop.setEnabled(True); self.open_button.setEnabled(False)
            for key in self.values: self.values[key].setText('—'); self.alerts[key].setText('Awaiting telemetry'); self.bars[key].setValue(0)
            for c in self.curves: c.setData([],[])
            for l in self.threshold_lines: l.hide()
            self.status.setText('INITIALIZING'); self.evidence.setText('Loading detector and precomputing trajectory.'); self.detail.setText('Starting a fresh simulation and detector state.'); self.plots[2].setYRange(0,10,padding=0)
            self.mode.setEnabled(False); self.ai_label.setText('AI disabled' if trial_args.ai=='off' else 'AI: awaiting decision event')
            mon=self.monitor
            def work():
                try: mon.send(('done',run(trial_args,mon)))
                except Exception: mon.send(('error',traceback.format_exc()))
            self.worker=threading.Thread(target=work,name='topa-physics',daemon=False); self.worker.start()
        def command(self,action):
            if self.monitor and self.worker and self.worker.is_alive() and not self.monitor.stop.is_set():
                sample=self.samples[-1] if self.samples else {}
                self.monitor.commands.put((action,time.perf_counter(),'human',sample.get('episode_id')))
                self.detail.setText('Operator command queued: '+action)
        def end_trial(self):
            if self.monitor: self.monitor.stop.set(); self.stop.setEnabled(False); self.status.setText('ENDING TRIAL')
            for b in self.buttons.values(): b.setEnabled(False)
        def open_results(self):
            if self.output: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.output)))
        def refresh(self):
            if self.monitor is None: return
            begin=time.perf_counter(); new=[]; terminal=None; saving=False
            while True:
                try: kind,payload=self.monitor.messages.get_nowait()
                except queue.Empty: break
                if kind=='ready':
                    self.duration=payload['duration']; self.thresholds=[payload['thresholds'][z] for z in TARGETS]
                    for plot in self.plots: plot.setXRange(0,self.duration,padding=0)
                    for ln,v in zip(self.threshold_lines,self.thresholds):
                        if np.isfinite(v): ln.setValue(100*v); ln.show()
                    if not self.monitor.stop.is_set(): self.status.setText('RUNNING')
                elif kind=='ai': self.ai_label.setText(payload['text'])
                elif kind=='sample': new.append(payload)
                elif kind=='saving': saving=True; self.status.setText('SAVING RESULTS'); [b.setEnabled(False) for b in self.buttons.values()]
                elif kind in ('done','error'): terminal=(kind,payload)
            if new:
                if self.last_frame is not None: self.frame_intervals.append((begin-self.last_frame)*1000)
                self.last_frame=begin; self.samples.extend(new); d=new[-1]
                for key,p,a,threshold in zip(('active','fault'),d['prob'],d['alerts'],self.thresholds):
                    self.values[key].setText(f'{p:.3%}'); self.values[key].setStyleSheet('color:#b45309;' if a else 'color:#126c73;')
                    self.bars[key].setValue(round(1000*p)); thresh=f'{threshold:.0%}' if threshold is not None and np.isfinite(threshold) else 'disabled'
                    self.alerts[key].setText(('ADVISORY' if not d['valid'] else 'CONFIRMED ALERT' if a else 'Monitoring')+'  |  threshold '+thresh)
                self.values['error'].setText(f"{d['error']:.2f} mm"); self.alerts['error'].setText(f"Inference: {d['inference_ms']:.2f} ms")
                self.values['clock'].setText(f"{d['task_time']:.2f} s"); self.alerts['clock'].setText(f"Elapsed: {d['time']:.2f} s | {d['phase']}"); self.bars['clock'].setValue(round(1000*d['task_time']/self.duration))
                state=d['state']; self.exec_label.setText(d['authority']+' | '+state+(' | verifying '+str(d['verification_count'])+'/20' if state=='VERIFYING' else ''))
                enabled=not self.monitor.stop.is_set() and terminal is None and not saving
                for key,b in self.buttons.items(): b.setEnabled(enabled and human_enabled(self.mode.currentText(),d['authority'],d['decision_pending'],state=='RUNNING'))
                if enabled: self.status.setText(state)
                if d['decision_pending'] and d['initial_alert'] is not None:
                    e0=d['initial_alert']; remain=d['human_remaining_s']
                    msg=(f"Decision {d['episode_id']} remains open. Initial active: {e0['active_probability']:.1%}; fault: {e0['fault_probability']:.1%}; error: {e0['error_mm']:.2f} mm. "
                         +('Live alert present. ' if any(d['alerts']) else 'Live alert has cleared; review the evidence. '))
                    if remain is not None: msg+=f"Human response window: {remain:.1f} s (or until task ends)."
                    else: msg+='Awaiting '+d['authority']+'.'
                elif not d['valid']: msg='Advisory only: intervention / post-resume detector inputs are outside the validated training domain.'
                elif self.mode.currentText()=='human-only': msg='Monitoring: human may PAUSE or CONTINUE at any time while running.'
                else: msg='Monitoring: no open decision event.'
                self.evidence.setText(msg)
                # Refresh display at ~25 Hz while retaining every 100 Hz detector sample.
                ts=np.asarray([x['time'] for x in self.samples]); ps=np.asarray([x['prob'] for x in self.samples]); es=np.asarray([x['error'] for x in self.samples]);
                for c,y in zip(self.curves,(100*ps[:,0],100*ps[:,1],es)): c.setData(ts,y)
                for plot in self.plots: plot.setXRange(0,max(self.duration,float(ts[-1])+0.2),padding=0)
                self.plots[2].setYRange(0,max(10,float(es.max())*1.12),padding=0)
                self.view.sample=d; self.view.history=[(x['desired'],x['observed']) for x in self.samples[::5]]; self.view.update()
                self.update_times.append((time.perf_counter()-begin)*1000)
            if terminal:
                kind,payload=terminal; self.stop.setEnabled(False); self.start.setEnabled(True); self.mode.setEnabled(True); self.setup.show()
                for b in self.buttons.values(): b.setEnabled(False)
                if kind=='error':
                    self.status.setText('ERROR'); self.detail.setText(str(payload).strip().splitlines()[-1]); print(payload,flush=True)
                    self.output=self.reserved; self.open_button.setEnabled(self.output is not None)
                else:
                    self.output=payload if payload is not None else self.reserved; self.open_button.setEnabled(self.output is not None)
                    outcome=json.loads((payload/'summary.json').read_text())['outcome'] if payload else 'ended'
                    self.status.setText(outcome.replace('_',' ').upper()); self.ai_label.setText('Trial ended; see AI event log.')
                    self.detail.setText(f'Saved: {payload}' if payload else 'Trial ended before telemetry collection.')
                    if payload is not None:
                        stats={'display_update_count':len(self.update_times),'received_detector_samples':len(self.samples),
                               'display_update_ms_median':float(np.median(self.update_times)) if self.update_times else None,
                               'display_interval_ms_median':float(np.median(self.frame_intervals)) if self.frame_intervals else None,
                               'display_interval_ms_p95':float(np.percentile(self.frame_intervals,95)) if self.frame_intervals else None,
                               'notes':'GUI data-update timing only; excludes asynchronous paint time. Not a GPU frame-rate measurement.'}
                        try: study.atomic_json(payload/'dashboard_metrics.json',stats)
                        except OSError as exc: self.detail.setText(f'Saved: {payload} | Dashboard metrics write failed: {exc}'); print(traceback.format_exc(),flush=True)
                try:
                    if self.reserved is not None:
                        final_status='error' if kind=='error' else (outcome if payload else 'ended_before_telemetry')
                        study.finish(args.study_root,self.reserved,final_status)
                except Exception as exc:
                    self.detail.setText(f'Results folder: {self.reserved} | Manifest update failed: {exc}'); print(traceback.format_exc(),flush=True)
                self.finished_status=kind
            if self.close_pending and self.worker is not None and not self.worker.is_alive(): self.close()
        def closeEvent(self,event):
            if self.worker is not None and self.worker.is_alive():
                self.close_pending=True; self.end_trial(); event.ignore()
            else: event.accept()
    window=Dashboard(); window.show(); app.exec()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,default=Path.home()/'Desktop'/'TOPA_HRI_V10_1_Pilots')
    parser.add_argument('--participant',default='P01')
    parser.add_argument('--scenario',default=None)
    parser.add_argument('--catalog',type=Path,default=ROOT/'v10_screening'/'scenario_catalog.json')
    parser.add_argument('--repetition',type=int,default=1)
    parser.add_argument('--detector',type=Path,help='Path to your trusted detector.joblib')
    parser.add_argument('--dataset',type=Path,help='Monte Carlo dataset root (for model or trial reproduction)')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--permutation',choices=tuple(mc.PERMUTATIONS),default='AB')
    parser.add_argument('--start',type=float,default=2.9)
    parser.add_argument('--duration',type=float,default=.1)
    parser.add_argument('--authority',choices=MODES,default='dynamic-shared')
    parser.add_argument('--decision-deadline',type=float,default=3.)
    parser.add_argument('--human-window',type=float,default=5.,help='Human decision window in wall-clock seconds, capped by task end')
    parser.add_argument('--ai-expected',type=float,default=1.5)
    parser.add_argument('--human-expected',type=float,default=1.)
    parser.add_argument('--review-mm',type=float,default=5.)
    parser.add_argument('--fallback-mm',type=float,default=8.)
    parser.add_argument('--guard-mm',type=float,default=30.)
    parser.add_argument('--hold-s',type=float,default=.5)
    parser.add_argument('--max-extra-time',type=float,default=60.)
    parser.add_argument('--recovery-ramp',type=float,default=1.)
    parser.add_argument('--recovery-timeout',type=float,default=5.)
    parser.add_argument('--ai',choices=('off','mock','gemini'),default='mock',help='Mock is local and does not contact Gemini')
    parser.add_argument('--model',default=DEFAULT_MODEL)
    parser.add_argument('--ai-timeout',type=float,default=8.)
    parser.add_argument('--mock-delay',type=float,default=.5)
    args=parser.parse_args()
    args.study_root=args.study_root.expanduser().resolve()
    if args.catalog.exists():
        catalog=json.loads(args.catalog.read_text())
        study.SCENARIOS.update({r['scenario_id']:r for r in catalog['scenarios']})
        args.dataset=Path(catalog['dataset']) if args.dataset is None else args.dataset
        args.detector=Path(catalog['detector']) if args.detector is None else args.detector
        if hashlib.sha256(args.detector.read_bytes()).hexdigest()!=catalog['detector_sha256']: parser.error('Detector differs from screening catalog; screen again.')
    elif args.scenario!='CUSTOM': parser.error('Run scenario_screen_v10.py first, or use --scenario CUSTOM for deterministic baseline.')
    if args.scenario is None: args.scenario=next(iter(study.SCENARIOS),'CUSTOM')
    if args.scenario not in (*study.SCENARIOS,'CUSTOM'): parser.error('Scenario not present in screening catalog.')
    try: study.participant_id(args.participant)
    except ValueError as exc: parser.error(str(exc))
    if not 1<=args.repetition<=999: parser.error('Repetition must be 1–999.')
    if args.headless: parser.error('Use the GUI for timed V10 decisions.')
    if args.ai=='off': parser.error('Choose mock or gemini; human-only mode automatically disables AI.')
    try: Policy(ai_expected_s=args.ai_expected,human_expected_s=args.human_expected,ai_deadline_s=args.decision_deadline,review_mm=args.review_mm,fallback_mm=args.fallback_mm,guard_mm=args.guard_mm,hold_s=args.hold_s)
    except ValueError as exc: parser.error(str(exc))
    if not all(np.isfinite(x) and x>0 for x in (args.ai_timeout,args.decision_deadline,args.human_window)) or not np.isfinite(args.mock_delay) or args.mock_delay<0: parser.error('Invalid AI timing')
    if args.ai=='gemini' and not (os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')): parser.error('Set GEMINI_API_KEY in your terminal first.')
    if not all(np.isfinite(x) and x>0 for x in (args.max_extra_time,args.recovery_ramp,args.recovery_timeout)) or args.recovery_timeout<=args.recovery_ramp+.2: parser.error('Invalid recovery settings')
    if not np.isfinite(args.start) or not np.isfinite(args.duration): parser.error('Invalid start or duration')
    if args.headless: run(args)
    else: launch_dashboard(args)

if __name__=='__main__': main()
