"""Causal, phase-conditioned probabilistic detector for local MuJoCo datasets.

Run: python topa_detector.py --dataset monte_carlo_results/mc_...
The observation-only feature extractor can subsequently be reused online.
No hardware/network interface. Labels are only used offline.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             log_loss, precision_score, recall_score)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEYS=("time_s","phase_id","xyz_des_m","xyz_observed_m","q_des_rad",
      "q_observed_rad","qdot_des_rad_s","qdot_observed_rad_s")
TARGETS=("active_topa","unresolved_reference_fault")
PHASES=8
TAUS=(.03,.10,.30)
CONSECUTIVE=3

def load_npz(path,keys):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in keys}

def residuals(obs):
    return np.column_stack(((obs["xyz_observed_m"]-obs["xyz_des_m"])*1000,
                            (obs["q_observed_rad"]-obs["q_des_rad"])*1000,
                            obs["qdot_observed_rad_s"]-obs["qdot_des_rad_s"]))

def phase_baseline(trials):
    # Fit only on nominal training runs. Floors are numerical/engineering choices.
    r=np.concatenate([residuals(x["obs"]) for x in trials])
    p=np.concatenate([x["obs"]["phase_id"] for x in trials])
    centers=[]; scales=[]
    floor=np.array([.15]*3+[.15]*3+[.005]*3)
    for phase in range(PHASES):
        v=r[p==phase]
        if len(v)==0: raise ValueError(f"No training data for phase {phase}")
        med=np.median(v,axis=0)
        centers.append(med)
        scales.append(np.maximum(1.4826*np.median(np.abs(v-med),axis=0),floor))
    return np.array(centers),np.array(scales)

def ewma(x,dt,tau):
    a=-np.expm1(-dt/tau)
    out=np.empty_like(x,dtype=float); out[0]=x[0]
    for k in range(1,len(x)):
        out[k]=out[k-1]+a*(x[k]-out[k-1])
    return out

def features(obs,center,scale,dt):
    # All calculations are causal; no centered windows or future observations.
    p=obs["phase_id"].astype(int)
    r=residuals(obs)
    z=(r-center[p])/scale[p]
    cart=np.linalg.norm(r[:,:3],axis=1)
    joint=np.linalg.norm(r[:,3:6],axis=1)
    velocity=np.linalg.norm(r[:,6:9],axis=1)
    norms=np.column_stack([cart,joint,velocity]+[
        np.linalg.norm(z[:,i:i+3],axis=1) for i in (0,3,6)])
    smooth=[ewma(norms,dt,tau) for tau in TAUS]
    growth=np.vstack((np.zeros((1,6)),np.diff(smooth[1],axis=0)/dt))
    qspeed=np.linalg.norm(obs["qdot_des_rad_s"],axis=1)
    # Signed residuals retain directional evidence. No absolute time, trial ID,
    # permutation, matched attack schedule, true error or privileged offsets.
    X=np.column_stack([z,norms,*smooth,growth,qspeed,np.eye(PHASES)[p]])
    names=([f"z_{i}" for i in range(9)]+[f"norm_{i}" for i in range(6)]
           +[f"ewma_{tau:g}_{i}" for tau in TAUS for i in range(6)]
           +[f"growth_{i}" for i in range(6)]+["desired_joint_speed"]
           +[f"phase_{i}" for i in range(PHASES)])
    return X,names

def calibrated_predict(model,cal,X):
    raw=model.decision_function(X).reshape(-1,1)
    return cal.predict_proba(raw)[:,1]

def sustained(p,threshold,n=CONSECUTIVE):
    mask=np.asarray(p)>=threshold
    out=np.zeros(len(mask),dtype=bool)
    count=0
    for k,b in enumerate(mask):
        count=count+1 if b else 0
        out[k]=count>=n
    return out

def reliability(y,p,bins=10):
    result=[]
    for i in range(bins):
        lo,hi=i/bins,(i+1)/bins
        mask=(p>=lo)&((p<hi) if i<bins-1 else (p<=hi))
        if mask.any():
            result.append(dict(bin=i,count=int(mask.sum()),mean_pred=float(p[mask].mean()),
                               observed_rate=float(y[mask].mean())))
    return result

def choose_threshold(nominal_probs):
    # Highest sensitivity subject to <= 5% calibration nominal trials with any
    # sustained alert, over a fixed candidate grid. If no threshold works, use
    # infinity, explicitly disabling alarms rather than hiding the failure.
    grid=np.unique(np.r_[np.linspace(.01,.99,99),.995,.999,.9999,1.0])
    for threshold in grid:
        rate=np.mean([sustained(p,threshold).any() for p in nominal_probs])
        if rate<=.05:
            return float(threshold),float(rate)
    return float("inf"),0.0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    root=args.dataset.resolve()
    cfg=json.loads((root/"config.json").read_text())
    if cfg.get("status")!="complete": raise ValueError("Dataset not complete")
    dt=1/float(cfg["sample_hz"])
    manifest=pd.read_csv(root/"manifest.csv")
    if manifest.trial_id.duplicated().any(): raise ValueError("Duplicate trial IDs")
    if manifest.groupby("pair_id").split.nunique().max()!=1:
        raise ValueError("Pair leakage across splits")
    if not (manifest.groupby("pair_id").condition.agg(lambda x:set(x)=={"nominal","topa"} and len(x)==2)).all():
        raise ValueError("Incomplete matched pair")
    trials=[]
    for row in manifest.itertuples(index=False):
        obs=load_npz(root/"observations"/f"{row.trial_id}.npz",KEYS)
        lab=load_npz(root/"labels"/f"{row.trial_id}.npz",("time_s",*TARGETS))
        if not np.array_equal(obs["time_s"],lab["time_s"]):
            raise ValueError(f"Time mismatch {row.trial_id}")
        if len(lab["time_s"])!=row.samples or not np.allclose(np.diff(obs["time_s"]),dt):
            raise ValueError(f"Sample mismatch {row.trial_id}")
        if not all(np.isfinite(v).all() for v in obs.values()):
            raise ValueError(f"Invalid observations {row.trial_id}")
        trials.append(dict(id=row.trial_id,pair=row.pair_id,split=row.split,
                           condition=row.condition,obs=obs,labels=lab))
    center,scale=phase_baseline([x for x in trials if x["split"]=="train" and x["condition"]=="nominal"])
    for x in trials:
        x["X"],names=features(x["obs"],center,scale,dt)
    def select(split):
        return [x for x in trials if x["split"]==split]
    def stack(rows,target):
        return np.concatenate([r["X"] for r in rows]),np.concatenate([r["labels"][target] for r in rows])
    train,calibration,test=map(select,("train","calibration","test"))
    out=args.output or root/"detector_results"
    out.mkdir(parents=True,exist_ok=True)
    bundle={"center":center,"scale":scale,"dt":dt,"feature_names":names,
            "taus":TAUS,"consecutive":CONSECUTIVE,"models":{}}
    report={}; event_rows=[]; reliability_rows=[]
    for target in TARGETS:
        xt,yt=stack(train,target); xc,yc=stack(calibration,target); xe,ye=stack(test,target)
        for y in (yt,yc,ye):
            if len(np.unique(y))!=2: raise ValueError(f"{target}: both classes required in each split")
        # Class balancing aids rare-event learning; calibration restores the
        # empirical probability scale using unweighted, independent examples.
        model=make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=1000,random_state=42))
        model.fit(xt,yt)
        cal=LogisticRegression(C=1e6,max_iter=1000)
        cal.fit(model.decision_function(xc).reshape(-1,1),yc)
        probs=calibrated_predict(model,cal,xe)
        raw_probs=model.predict_proba(xe)[:,1]
        threshold,cal_rate=choose_threshold([calibrated_predict(model,cal,x["X"])
                                           for x in calibration if x["condition"]=="nominal"])
        alerts=[]; test_nominal_alarm=[]; positives=0; hits=0; latencies=[]
        for x in test:
            p=calibrated_predict(model,cal,x["X"])
            y=x["labels"][target].astype(bool)
            alarm=sustained(p,threshold)
            alerts.append(alarm)
            if x["condition"]=="nominal": test_nominal_alarm.append(bool(alarm.any()))
            idx=np.flatnonzero(y)
            hit=np.flatnonzero(y&alarm)
            latency=None
            if len(idx):
                positives+=1
                if len(hit):
                    hits+=1
                    latency=float((x["obs"]["time_s"][hit[0]]-x["obs"]["time_s"][idx[0]])*1000)
                    latencies.append(latency)
            event_rows.append(dict(target=target,trial_id=x["id"],condition=x["condition"],
                                   positive_samples=int(y.sum()),any_alarm=bool(alarm.any()),
                                   detected_during_positive=bool(len(hit)),
                                   any_alarm_outside_positive=bool((alarm&~y).any()),
                                   latency_ms=latency))
            if target=="unresolved_reference_fault":
                # Save probabilities only for held-out trials for inspection.
                pr=out/"test_predictions"; pr.mkdir(exist_ok=True)
                np.savez_compressed(pr/f'{x["id"]}.npz',time_s=x["obs"]["time_s"],
                                    probability=p,label=y,alarm=alarm)
        alert=np.concatenate(alerts)
        rel=reliability(ye,probs)
        reliability_rows.extend([dict(target=target,**r) for r in rel])
        metrics=dict(test_samples=len(ye),test_prevalence=float(ye.mean()),
                     roc_auc=float(roc_auc_score(ye,probs)),
                     pr_auc_average_precision=float(average_precision_score(ye,probs)),
                     brier=float(brier_score_loss(ye,probs)),
                     uncalibrated_brier=float(brier_score_loss(ye,raw_probs)),
                     prevalence_baseline_brier=float(brier_score_loss(ye,np.full(len(ye),yc.mean()))),
                     log_loss=float(log_loss(ye,probs,labels=[0,1])),
                     calibration_threshold=None if not np.isfinite(threshold) else threshold,
                     calibration_nominal_trial_false_alarm_rate=cal_rate,
                     test_nominal_trial_false_alarm_rate=float(np.mean(test_nominal_alarm)),
                     test_sample_precision=float(precision_score(ye,alert,zero_division=0)),
                     test_sample_recall=float(recall_score(ye,alert,zero_division=0)),
                     test_positive_trials=positives,test_detected_positive_trials=hits,
                     test_median_detection_latency_ms=float(np.median(latencies)) if latencies else None)
        report[target]=metrics
        bundle["models"][target]={"model":model,"calibrator":cal,"threshold":threshold}
        fig,ax=plt.subplots(figsize=(5,5))
        ax.plot([0,1],[0,1],"--",label="Perfect calibration")
        ax.plot([r["mean_pred"] for r in rel],[r["observed_rate"] for r in rel],"o-",label="Held-out test")
        ax.set(xlabel="Mean predicted probability",ylabel="Observed positive fraction",xlim=(0,1),ylim=(0,1),title=target)
        ax.legend(); fig.tight_layout(); fig.savefig(out/f"reliability_{target}.png",dpi=160); plt.close(fig)
        print(target,json.dumps(metrics,indent=2),flush=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.DataFrame(event_rows).to_csv(out/"trial_metrics.csv",index=False)
    pd.DataFrame(reliability_rows).to_csv(out/"reliability_bins.csv",index=False)
    joblib.dump(bundle,out/"detector.joblib")
    print(f"Saved to {out}")

if __name__=="__main__":
    main()
