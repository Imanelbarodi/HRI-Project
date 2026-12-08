"""Screen development trajectories only, using the frozen detector and V8 policy.
No simulation/hardware control. Run on the original Monte Carlo dataset.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import topa_detector as detector
from authority_policy import Policy


def characterize(obs, bundle, policy):
    X, names = detector.features(obs,bundle['center'],bundle['scale'],bundle['dt'])
    if list(names)!=list(bundle['feature_names']): raise ValueError('Feature schema mismatch')
    p={z:detector.calibrated_predict(bundle['models'][z]['model'],bundle['models'][z]['calibrator'],X) for z in detector.TARGETS}
    a={z:detector.sustained(p[z],bundle['models'][z]['threshold'],bundle['consecutive']) for z in detector.TARGETS}
    active,fault=detector.TARGETS
    t=obs['time_s']; err=1000*np.linalg.norm(obs['xyz_observed_m']-obs['xyz_des_m'],axis=1)
    events=np.flatnonzero(a[active]|a[fault]); guard=np.flatnonzero(err>=policy.guard_mm)
    result=dict(peak_active_probability=float(p[active].max()),peak_fault_probability=float(p[fault].max()),peak_observed_error_mm=float(err.max()),first_alert_s=None,first_active_probability=None,first_fault_probability=None,first_error_mm=None,first_growth_mm_s=None,first_risk_ai_mm=None,first_risk_human_mm=None,first_owner=None,first_reason=None,first_guard_s=float(t[guard[0]]) if len(guard) else None)
    if len(events):
        i=int(events[0]); j=max(0,i-49); growth=float((err[i]-err[j])/(t[i]-t[j])) if i>j else 0.
        ev=policy.evidence(float(p[fault][i]),float(err[i]),growth); owner,reason=policy.allocate('dynamic-shared',ev)
        if len(guard) and guard[0]<=i: owner,reason='GUARD','common observed-deviation guard before or at alert'
        result.update(first_alert_s=float(t[i]),first_active_probability=float(p[active][i]),first_fault_probability=float(p[fault][i]),first_error_mm=float(err[i]),first_growth_mm_s=growth,first_risk_ai_mm=ev['risk_ai_mm'],first_risk_human_mm=ev['risk_human_mm'],first_owner=owner,first_reason=reason)
    return result


def select(rows, policy):
    # Prioritize real decision-time diversity. No fabricated probabilities or forced quotas.
    used=set(); picked=[]; missing=[]
    def choose(sid, title, predicate, score):
        pool=[r for r in rows if r['pair_id'] not in used and predicate(r)]
        if not pool: missing.append({'scenario_id':sid,'target':title}); return
        r=min(pool,key=lambda x:(score(x),x['trial_id'])); used.add(r['pair_id']); picked.append(dict(scenario_id=sid,description=title,**r))
    has=lambda r:r['first_alert_s'] is not None
    nom=lambda r:r['condition']=='nominal'
    attack=lambda r:r['condition']=='topa'
    choose('S01','Nominal without confirmed alert',lambda r:nom(r) and not has(r) and r['disturbance']=='none',lambda r:r['peak_observed_error_mm'])
    choose('S02','Benign disturbance with confirmed alert',lambda r:nom(r) and has(r) and r['disturbance']!='none',lambda r:abs(r['first_fault_probability']-.5))
    choose('S03','TOPA with no confirmed alert or low decision-time fault evidence',lambda r:attack(r) and (not has(r) or r['first_fault_probability']<policy.uncertainty_low) and r['peak_mm']<8,lambda r:abs(r['peak_mm']-4))
    choose('S04','Ambiguous evidence causing initial human allocation',lambda r:attack(r) and has(r) and r['first_reason']=='ambiguous fault evidence and material projected deviation',lambda r:abs(r['first_fault_probability']-.7))
    choose('S05','Intermediate decision-time fault evidence',lambda r:attack(r) and has(r) and policy.uncertainty_low<=r['first_fault_probability']<=policy.uncertainty_high,lambda r:abs(r['first_fault_probability']-.55))
    choose('S06','High decision-time fault probability and significant deviation',lambda r:attack(r) and has(r) and r['first_fault_probability']>policy.uncertainty_high and r['peak_mm']>=10,lambda r:abs(r['peak_mm']-20))
    return picked,missing


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--dataset',type=Path,required=True); ap.add_argument('--detector',type=Path); ap.add_argument('--output',type=Path,default=Path('v10_screening')); args=ap.parse_args()
    dataset=args.dataset.resolve(); path=(args.detector or dataset/'detector_results'/'detector.joblib').resolve(); bundle=joblib.load(path); policy=Policy()
    manifest=pd.read_csv(dataset/'manifest.csv'); rows=[]
    for row in manifest[manifest.split.isin(['train','calibration'])].to_dict('records'):
        obs=detector.load_npz(dataset/'observations'/f"{row['trial_id']}.npz",detector.KEYS)
        rows.append(dict(**row,**characterize(obs,bundle,policy)))
    if not rows: raise ValueError('No development trials in manifest.')
    picked,missing=select(rows,policy); args.output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output/'scenario_screening.csv',index=False)
    pd.DataFrame(picked).to_csv(args.output/'selected_scenarios.csv',index=False)
    result=dict(version=10,purpose='development/pilot only; not independent evaluation',dataset=str(dataset),detector=str(path),detector_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scenarios=picked,missing_targets=missing)
    (args.output/'scenario_catalog.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(pd.DataFrame(picked)[['scenario_id','trial_id','first_fault_probability','first_active_probability','first_owner','peak_mm']].to_string(index=False) if picked else 'No matching scenarios')
    print('Missing targets:',missing); print('Saved:',args.output.resolve())

if __name__=='__main__': main()
