"""V10.1 study bookkeeping for the local simulation; no participant names required."""
import csv
import json
import math
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
import fcntl  # macOS/Linux

MODES=('human-only','ai-only','static-shared','dynamic-shared')
# Loaded from the screened pilot catalog at application startup.
SCENARIOS={}
FIELDS=['protocol_version','human_window_s','decision_episodes','human_continue_decisions','human_pause_decisions','human_manual_decisions','human_no_response_timeouts','human_no_response_trial_end','ai_unresolved_trial_end','run_id','participant_id','condition','scenario_id','repetition','status','started_utc','finished_utc','relative_path','permutation','start_s','duration_s','ai_backend','ai_model','decision_deadline_s','mock_delay_s','completed','outcome','rms_true_error_mm','rms_running_error_mm','peak_true_error_mm','simulation_duration_s','task_duration_s','wall_duration_s','paused_duration_s','recovery_duration_s','downtime_s','human_decisions','ai_decisions','fallback_decisions','guard_pauses','authority_transitions','ai_requests','ai_responses','ai_deadline_misses','ai_stale_responses','ai_api_latency_ms_median','verified_recoveries','failed_recoveries','detector_sha256','source_trial_id','source_split','noise_seed','cartesian_noise_mm','encoder_noise_mrad','disturbance','first_alert_s','first_active_probability','first_fault_probability','first_error_mm','first_owner','first_reason','peak_active_probability','peak_fault_probability']

def now(): return datetime.now(timezone.utc).isoformat(timespec='milliseconds')

def participant_id(value):
    m=re.fullmatch(r'P(\d{1,4})',value.strip().upper())
    if not m or int(m[1])<1: raise ValueError('Enter participant ID such as P01 or P12 (no names).')
    return f'P{int(m[1]):02d}'

def parent(root, participant, mode, scenario, repetition):
    if mode not in MODES or scenario not in (*SCENARIOS,'CUSTOM') or not 1<=int(repetition)<=999:
        raise ValueError('Invalid condition, scenario or repetition.')
    return Path(root).expanduser().resolve()/participant_id(participant)/mode/scenario/f'Trial_{int(repetition):02d}'

def atomic_json(path, data):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def reserve(root, participant, mode, scenario, repetition, args):
    root=Path(root).expanduser().resolve()
    dest=parent(root,participant,mode,scenario,repetition)
    run_id=datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ_')+uuid.uuid4().hex[:10]
    out=dest/run_id; out.mkdir(parents=True,exist_ok=False)
    meta=dict(protocol_version='10.1',human_window_s=float(args.human_window),run_id=run_id,participant_id=participant_id(participant),condition=mode,scenario_id=scenario,repetition=int(repetition),status='running',started_utc=now(),relative_path=str(out.relative_to(root)),permutation=args.permutation,start_s=float(args.start),duration_s=float(args.duration),ai_backend=args.ai,ai_model=args.model if args.ai=='gemini' else args.ai,decision_deadline_s=float(args.decision_deadline),mock_delay_s=float(args.mock_delay))
    row=getattr(args,'scenario_row',None)
    if row is not None: meta.update(source_trial_id=row['trial_id'],source_split=row['split'],noise_seed=int(row['seed']),cartesian_noise_mm=row['cartesian_noise_mm'],encoder_noise_mrad=row['encoder_noise_mrad'],disturbance=row['disturbance'])
    atomic_json(out/'experiment_metadata.json',meta)
    update_manifest(root,meta)
    return out

def update_manifest(root, row):
    """Locked, atomic upsert by unique run ID; safe against duplicate callbacks."""
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    manifest=root/'experiment_manifest.csv'
    with (root/'.manifest.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=[]
        if manifest.exists():
            with manifest.open(newline='',encoding='utf-8') as f:
                rows=list(csv.DictReader(f))
        rows=[r for r in rows if r.get('run_id')!=row['run_id']]+[row]
        rows.sort(key=lambda r:r.get('started_utc',''))
        fd,tmp=tempfile.mkstemp(prefix='.manifest.',dir=root)
        try:
            with os.fdopen(fd,'w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore'); w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,manifest)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        fcntl.flock(lock,fcntl.LOCK_UN)

def finish(root, out, status):
    out=Path(out); meta=json.loads((out/'experiment_metadata.json').read_text())
    report=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else {}
    meta.update({k:v for k,v in report.items() if k in FIELDS and k not in meta})
    if report:
        meta['downtime_s']=report['paused_duration_s']+report['recovery_duration_s']
        summary_scenario=report.get('scenario',{})
        for k in ('permutation','start_s','duration_s'):
            if k in summary_scenario: meta[k]=summary_scenario[k]
    meta['status']=status; meta['finished_utc']=now()
    atomic_json(out/'experiment_metadata.json',meta)
    if report:
        report['experiment']=meta
        atomic_json(out/'summary.json',report)
    update_manifest(Path(root).expanduser().resolve(),meta)
    return meta
