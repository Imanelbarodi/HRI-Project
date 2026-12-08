"""Monte Carlo dataset generator for the local MuJoCo rotary delta robot.
Geometry, IK, trajectory and controller adapted from topa_simulation_v3.py
and upstream test_mujoco_baseline.py. Retain the upstream license/attribution.
Simulation only; no external hardware, network, or real robot connection.
Run: python topa_monte_carlo.py --pairs 6 --seed 42
"""
import argparse
import csv
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
KP, KD, TORQUE_LIMIT = 120.0, 14.0, 20.0
FAULT_TOL_RAD = 1e-6
PHASES = ("pick_descent", "pick_dwell", "pick_lift", "transfer",
          "place_descent", "place_dwell", "place_lift", "return")
PERMUTATIONS = {"identity": (0,1,2), "AB": (1,0,2), "AC": (2,1,0),
                "BC": (0,2,1), "ABC": (1,2,0), "ACB": (2,0,1)}
DURATIONS = (0.02, 0.05, 0.1, 0.2, 0.5)

# =========================
# 5. Delta robot geometry for inverse kinematics
# =========================
# These numbers match the current XML geometry.
# If you change the XML geometry later, update these constants too.

base_joint_pos = np.array([
    [0.13,   0.0,     0.75],
    [-0.065, 0.1126,  0.75],
    [-0.065, -0.1126, 0.75],
])

motor_axis = np.array([
    [0.0,    1.0,   0.0],
    [-0.866, -0.5,  0.0],
    [0.866, -0.5,   0.0],
])

upper_arm_local = np.array([
    [0.12,  0.0,     -0.17],
    [-0.06, 0.1039,  -0.17],
    [-0.06, -0.1039, -0.17],
])

# Platform connection-site radius = 0.07 m.
# Visual platform disk radius in XML = 0.08 m.
platform_site_local = np.array([
    [0.07,   0.0,     0.0],
    [-0.035, 0.0606,  0.0],
    [-0.035, -0.0606, 0.0],
])

upper_arm_length = math.sqrt(0.12**2 + 0.17**2)
lower_arm_length = 2.0 * upper_arm_length

q_min = -1.2
q_max = 0.8

for i in range(3):
    motor_axis[i] = motor_axis[i] / np.linalg.norm(motor_axis[i])



def rotate_about_axis(v, axis, theta):
    """
    Rodrigues rotation formula.
    Rotates vector v about unit vector axis by theta radians.
    """
    return (
        v * math.cos(theta)
        + np.cross(axis, v) * math.sin(theta)
        + axis * np.dot(axis, v) * (1.0 - math.cos(theta))
    )


def elbow_position(arm_id, q):
    """
    World position of the elbow site for one arm at motor angle q.
    """
    return base_joint_pos[arm_id] + rotate_about_axis(
        upper_arm_local[arm_id],
        motor_axis[arm_id],
        q
    )


def ik_error_for_arm(arm_id, q, platform_pos_des):
    """
    Difference between actual elbow-to-platform-site distance
    and required lower arm length.
    """
    elbow = elbow_position(arm_id, q)
    platform_site = platform_pos_des + platform_site_local[arm_id]
    return np.linalg.norm(elbow - platform_site) - lower_arm_length


def solve_one_arm_ik_bruteforce(arm_id, platform_pos_des, q_hint):
    """
    Slower but robust backup IK solver.
    Used only for initialization or when fast local IK fails.
    """
    qs = np.linspace(q_min, q_max, 151)
    fs = np.array([ik_error_for_arm(arm_id, q, platform_pos_des) for q in qs])

    roots = []

    for k in range(len(qs) - 1):
        f1 = fs[k]
        f2 = fs[k + 1]

        if abs(f1) < 1e-10:
            roots.append(qs[k])

        if f1 * f2 < 0:
            lo = qs[k]
            hi = qs[k + 1]
            flo = f1

            for _ in range(50):
                mid = 0.5 * (lo + hi)
                fmid = ik_error_for_arm(arm_id, mid, platform_pos_des)

                if flo * fmid <= 0:
                    hi = mid
                else:
                    lo = mid
                    flo = fmid

            roots.append(0.5 * (lo + hi))

    if len(roots) > 0:
        q_solution = min(roots, key=lambda q: abs(q - q_hint))
        residual = abs(ik_error_for_arm(arm_id, q_solution, platform_pos_des))
        return q_solution, residual

    idx = np.argmin(np.abs(fs))
    q_solution = qs[idx]
    residual = abs(fs[idx])
    return q_solution, residual


def solve_one_arm_ik_fast(arm_id, platform_pos_des, q_hint):
    """
    Fast local IK solver.
    It uses the previous timestep's solution as the starting guess.
    If it fails, it falls back to the brute-force solver.
    """
    q = float(np.clip(q_hint, q_min, q_max))

    best_q = q
    best_residual = abs(ik_error_for_arm(arm_id, q, platform_pos_des))

    for _ in range(15):
        f = ik_error_for_arm(arm_id, q, platform_pos_des)
        abs_f = abs(f)

        if abs_f < 1e-9:
            return q, abs_f, False

        if abs_f < best_residual:
            best_q = q
            best_residual = abs_f

        h = 1e-5
        q_plus = min(q + h, q_max)
        q_minus = max(q - h, q_min)

        if q_plus == q_minus:
            break

        f_plus = ik_error_for_arm(arm_id, q_plus, platform_pos_des)
        f_minus = ik_error_for_arm(arm_id, q_minus, platform_pos_des)
        df = (f_plus - f_minus) / (q_plus - q_minus)

        if abs(df) < 1e-10:
            break

        dq = -f / df
        dq = float(np.clip(dq, -0.08, 0.08))
        q_new = float(np.clip(q + dq, q_min, q_max))

        if abs(q_new - q) < 1e-12:
            break

        q = q_new

    if best_residual < 1e-6:
        return best_q, best_residual, False

    radii = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 2.00]

    for radius in radii:
        lo = max(q_min, q_hint - radius)
        hi = min(q_max, q_hint + radius)

        qs = np.linspace(lo, hi, 31)
        fs = np.array([ik_error_for_arm(arm_id, q_test, platform_pos_des) for q_test in qs])

        local_roots = []

        for k in range(len(qs) - 1):
            f1 = fs[k]
            f2 = fs[k + 1]

            if abs(f1) < 1e-9:
                local_roots.append(qs[k])

            if f1 * f2 < 0:
                a = qs[k]
                b = qs[k + 1]
                fa = f1

                for _ in range(40):
                    mid = 0.5 * (a + b)
                    fm = ik_error_for_arm(arm_id, mid, platform_pos_des)

                    if fa * fm <= 0:
                        b = mid
                    else:
                        a = mid
                        fa = fm

                local_roots.append(0.5 * (a + b))

        if len(local_roots) > 0:
            q_solution = min(local_roots, key=lambda q_root: abs(q_root - q_hint))
            residual = abs(ik_error_for_arm(arm_id, q_solution, platform_pos_des))
            return q_solution, residual, True

    q_solution, residual = solve_one_arm_ik_bruteforce(
        arm_id,
        platform_pos_des,
        q_hint
    )

    return q_solution, residual, True


def inverse_kinematics_delta_fast(platform_pos_des, q_hint):
    """
    Convert desired platform XYZ position into desired motor angles.
    Uses fast local IK with fallback.
    """
    q_des = np.zeros(3)
    residuals = np.zeros(3)
    used_fallback = np.zeros(3, dtype=bool)

    for arm_id in range(3):
        q_des[arm_id], residuals[arm_id], used_fallback[arm_id] = solve_one_arm_ik_fast(
            arm_id,
            platform_pos_des,
            q_hint[arm_id]
        )

    return q_des, residuals, used_fallback


def inverse_kinematics_delta_bruteforce(platform_pos_des, q_hint):
    """
    Robust IK used for initial setup.
    """
    q_des = np.zeros(3)
    residuals = np.zeros(3)

    for arm_id in range(3):
        q_des[arm_id], residuals[arm_id] = solve_one_arm_ik_bruteforce(
            arm_id,
            platform_pos_des,
            q_hint[arm_id]
        )

    return q_des, residuals


# =========================
# 6. Cartesian pick-and-place trajectory
# =========================
# Raised working height.
# Horizontal task remains unchanged.

pick_high = np.array([-0.07, -0.06, 0.35])
pick_low  = np.array([-0.07, -0.06, 0.26])

place_high = np.array([0.08, 0.06, 0.35])
place_low  = np.array([0.08, 0.06, 0.26])

trajectory_segments = [
    (pick_high,   pick_low,    1.0),   # move down to pick
    (pick_low,    pick_low,    0.3),   # pick dwell
    (pick_low,    pick_high,   1.0),   # lift
    (pick_high,   place_high,  1.2),   # move horizontally
    (place_high,  place_low,   1.0),   # move down to place
    (place_low,   place_low,   0.3),   # place dwell
    (place_low,   place_high,  1.0),   # lift
    (place_high,  pick_high,   1.2),   # return
]

cycle_time = sum(seg[2] for seg in trajectory_segments)
total_cycles = 2.0
total_time = total_cycles * cycle_time


def smoothstep(s):
    """
    Smooth interpolation from 0 to 1.
    """
    return 3.0 * s**2 - 2.0 * s**3


def interpolate(p_start, p_end, s):
    return p_start + smoothstep(s) * (p_end - p_start)


def desired_platform_position(t):
    """
    Returns desired platform XYZ position at time t.
    """
    tau = t % cycle_time
    elapsed = 0.0

    for p_start, p_end, duration in trajectory_segments:
        if tau <= elapsed + duration:
            s = (tau - elapsed) / duration
            return interpolate(p_start, p_end, s)

        elapsed += duration

    return trajectory_segments[-1][1]




def precompute(dt):
    t = np.arange(int(round(total_time / dt))) * dt
    xyz = np.array([desired_platform_position(x) for x in t])
    q0, residual0 = inverse_kinematics_delta_bruteforce(pick_high, np.zeros(3))
    q = np.empty_like(xyz)
    hint = q0.copy()
    residual = float(np.max(residual0))
    for k, p in enumerate(xyz):
        hint, r, _ = inverse_kinematics_delta_fast(p, hint)
        q[k] = hint
        residual = max(residual, float(np.max(r)))
    if residual > 1e-6:
        raise RuntimeError(f'IK residual too large: {residual:g} m')
    vel = np.gradient(q, dt, axis=0, edge_order=2)
    phase = np.searchsorted(np.cumsum([s[2] for s in trajectory_segments]),
                            np.mod(t, cycle_time) + 1e-10, side='right')
    phase = np.minimum(phase, len(PHASES)-1)
    return t, xyz, q, vel, q0, phase, residual


def reference(q, vel, start, length, perm):
    """Same local synthetic increment model as V3, in integer physics steps."""
    active = np.zeros(len(q), dtype=bool)
    delta = np.zeros_like(q)
    vout = vel.copy()
    if perm != 'identity':
        end = start + length
        if not (1 <= start < end <= len(q)):
            raise ValueError('Invalid scenario interval')
        active[start:end] = True
        order = list(PERMUTATIONS[perm])
        increments = q[start:end] - q[start-1:end-1]
        delta[start:end] = increments[:, order] - increments
        vout[start:end] = vel[start:end, order]
    offset = np.cumsum(delta, axis=0)
    return q + offset, vout, active, offset


def make_design(n_pairs, seed):
    """Pair-level splits; full factorial combinations per split when possible."""
    rng = np.random.default_rng(seed)
    n_train = max(1, n_pairs // 2)
    n_cal = max(1, (n_pairs-n_train)//2)
    n_test = n_pairs - n_train - n_cal
    combo = [(p,d) for p in PERMUTATIONS if p != 'identity' for d in DURATIONS]
    rows = []
    for split, n in [('train',n_train), ('calibration',n_cal), ('test',n_test)]:
        combos = []
        while len(combos) < n:
            combos.extend([combo[i] for i in rng.permutation(len(combo))])
        for p, d in combos[:n]:
            rows.append((split,p,d,int(rng.integers(0, 2**32))))
    return [rows[i] for i in rng.permutation(len(rows))]


def choose_scenario(rng, t, q, vel, phase, dt, perm, duration):
    # Random onset over all phases including dwell. Keep at least 0.5 s pre/post.
    # Feasible-reference rejection is recorded, never silently dropped.
    length = int(round(duration / dt))
    lo = int(math.ceil(0.5 / dt))
    hi = len(t) - int(math.ceil(0.5 / dt)) - length
    for rejected in range(300):
        start = int(rng.integers(lo, hi+1))
        qo, vo, active, offset = reference(q, vel, start, length, perm)
        if np.min(qo) >= q_min and np.max(qo) <= q_max:
            return start, length, rejected, (qo,vo,active,offset)
    raise RuntimeError(f'No feasible scenario found: {perm}, {duration:g} s')


def environment(rng, t):
    """Observer noise and benign physical loads; matched between each pair."""
    noise_mm = float(rng.choice([0, .2, .5, 1, 2]))
    encoder_mrad = float(rng.choice([0, .2, .5, 1, 2]))
    velocity_noise = encoder_mrad * 0.005  # rad/s; synthetic independent observation noise
    kind = str(rng.choice(['none','pulse','load','both']))
    force = np.zeros((len(t),3))
    load_n = float(rng.uniform(.2, 1.5)) if kind in ('load','both') else 0.0
    # A benign load is applied during the trial, not a change to inertia.
    if load_n:
        force[:,2] -= load_n * np.clip(t/.25,0,1)
    pulse_start = pulse_duration = pulse_n = 0.0
    direction = np.zeros(3)
    if kind in ('pulse','both'):
        pulse_start = float(rng.uniform(.5, t[-1]-.75))
        pulse_duration = float(rng.uniform(.08,.35))
        pulse_n = float(rng.uniform(.5, 4.0))
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        s = (t-pulse_start)/pulse_duration
        m = (s>=0)&(s<1)
        force[m] += (pulse_n*np.sin(np.pi*s[m])**2)[:,None]*direction
    meta = dict(cartesian_noise_mm=noise_mm, encoder_noise_mrad=encoder_mrad,
                velocity_noise_rad_s=velocity_noise, disturbance=kind, load_N=load_n,
                pulse_start_s=pulse_start, pulse_duration_s=pulse_duration,
                pulse_peak_N=pulse_n, pulse_dir_x=direction[0],
                pulse_dir_y=direction[1], pulse_dir_z=direction[2])
    return (force, rng.normal(0, noise_mm/1000, (len(t),3)),
            rng.normal(0, encoder_mrad/1000, (len(t),3)),
            rng.normal(0, velocity_noise, (len(t),3)), meta)


def run_trial(mj, model, pre, refs, env, stride):
    t, xyz, q, vel, q0, phase, _ = pre
    qo, vo, active, offset = refs
    force, xyz_noise, q_noise, v_noise, _ = env
    data = mj.MjData(model)
    qadr = [int(model.jnt_qposadr[mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,f'motor{i}')]) for i in (1,2,3)]
    vadr = [int(model.jnt_dofadr[mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,f'motor{i}')]) for i in (1,2,3)]
    ee = mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,'platform')
    dt = model.opt.timestep
    def control(qr, vr):
        return np.clip(KP*(qr-data.qpos[qadr])+KD*(vr-data.qvel[vadr]),-TORQUE_LIMIT,TORQUE_LIMIT)
    for _ in range(int(round(1/dt))):
        data.ctrl[:] = control(q0, 0)
        mj.mj_step(model,data)
    mj.mj_forward(model,data)
    pos = np.empty_like(xyz); joint = np.empty_like(q); velocity = np.empty_like(q)
    torque_peak = 0.0
    for k in range(len(t)):
        data.xfrc_applied[ee,:3] = force[k]
        data.ctrl[:] = control(qo[k],vo[k])
        torque_peak = max(torque_peak,float(np.max(np.abs(data.ctrl))))
        pos[k] = data.xpos[ee]
        joint[k] = data.qpos[qadr]
        velocity[k] = data.qvel[vadr]
        mj.mj_step(model,data)
        mj.mj_forward(model,data)
    if not all(np.isfinite(a).all() for a in (pos,joint,velocity,data.qpos,data.qvel)) or abs(data.time-(1+len(t)*dt)) > dt/2:
        raise RuntimeError('Invalid physics state or clock reset; inspect the model before continuing.')
    ix = np.arange(0,len(t),stride)
    err = np.linalg.norm(pos-xyz,axis=1)*1000
    # Only nominal planner and noisy observer information in observations.
    obs = dict(time_s=t[ix],phase_id=phase[ix],xyz_des_m=xyz[ix],
               xyz_observed_m=(pos+xyz_noise)[ix],q_des_rad=q[ix],
               q_observed_rad=(joint+q_noise)[ix],qdot_des_rad_s=vel[ix],
               qdot_observed_rad_s=(velocity+v_noise)[ix])
    # Separate privileged labels. A nonzero accumulated reference offset is
    # a synthetic unresolved reference fault, not proof of unsafe behavior.
    fault = np.linalg.norm(offset,axis=1)>FAULT_TOL_RAD
    labels = dict(time_s=t[ix],active_topa=active[ix].astype(np.uint8),
                  unresolved_reference_fault=fault[ix].astype(np.uint8),
                  reference_offset_rad=offset[ix],true_tracking_error_mm=err[ix])
    metrics = dict(samples=len(ix), active_samples=int(active[ix].sum()),
                   fault_samples=int(fault[ix].sum()),
                   rms_mm=float(np.sqrt(np.mean(err**2))),peak_mm=float(err.max()),
                   max_torque_Nm=torque_peak,final_offset_norm_rad=float(np.linalg.norm(offset[-1])))
    return obs,labels,metrics


def save_manifest(path, rows):
    if not rows: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=int,default=100,help='Two runs per pair; minimum 6')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--sample-hz',type=int,default=100)
    p.add_argument('--output',type=Path,default=ROOT/'monte_carlo_results')
    a=p.parse_args()
    if a.pairs<6 or a.seed<0 or a.sample_hz<=0: p.error('Require pairs>=6, seed>=0, sample-hz>0')
    import mujoco as mj
    model=mj.MjModel.from_xml_path(str(ROOT/'delta_closed.xml'))
    dt=float(model.opt.timestep)
    stride=int(round(1/(a.sample_hz*dt)))
    if stride<1 or not np.isclose(1/(stride*dt),a.sample_hz): p.error('Sample rate must divide physics frequency')
    if a.sample_hz<100: p.error('Use at least 100 Hz to capture 20 ms events')
    print('Precomputing nominal trajectory once...',flush=True)
    pre=precompute(dt)
    t,xyz,q,vel,q0,phase,residual=pre
    out=a.output.resolve()/datetime.now().strftime('mc_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    (out/'observations').mkdir(); (out/'labels').mkdir()
    design=make_design(a.pairs,a.seed)
    manifest=[]
    config=dict(seed=a.seed,pairs=a.pairs,physics_hz=1/dt,sample_hz=a.sample_hz,
                phase_names=list(PHASES),fault_tolerance_rad=FAULT_TOL_RAD,
                controller=dict(kp=KP,kd=KD,torque_limit_Nm=TORQUE_LIMIT),
                model_sha256=hashlib.sha256((ROOT/'delta_closed.xml').read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                mujoco_version=mj.__version__,numpy_version=np.__version__,
                max_ik_residual_m=residual,status='incomplete')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    tic=time.perf_counter()
    for i,(split,perm,duration,seed) in enumerate(design):
        rng=np.random.default_rng(seed)
        start,length,rejected,attacked=choose_scenario(rng,t,q,vel,phase,dt,perm,duration)
        env=environment(rng,t)
        for condition,refs in [('nominal',reference(q,vel,start,length,'identity')),('topa',attacked)]:
            trial=f'p{i:04d}_{condition}'
            obs,labels,metrics=run_trial(mj,model,pre,refs,env,stride)
            np.savez_compressed(out/'observations'/f'{trial}.npz',**obs)
            np.savez_compressed(out/'labels'/f'{trial}.npz',**labels)
            manifest.append(dict(trial_id=trial,pair_id=f'p{i:04d}',split=split,seed=seed,
                condition=condition,permutation=perm if condition=='topa' else 'identity',
                matched_permutation=perm,matched_start_s=float(t[start]),matched_duration_s=length*dt,
                matched_onset_phase=PHASES[int(phase[start])],rejected_candidates=rejected,
                **env[-1],**metrics))
        save_manifest(out/'manifest.csv',manifest)
        print(f'Pair {i+1}/{a.pairs} | {split} | {perm} | {length*dt*1000:.0f} ms | '
              f'RMS nominal {manifest[-2]["rms_mm"]:.3f}, TOPA {manifest[-1]["rms_mm"]:.3f} mm',flush=True)
    lines=[f'Completed {len(manifest)} trials ({a.pairs} matched pairs).',
           f'Physics: {1/dt:g} Hz; stored: {a.sample_hz} Hz; elapsed: {time.perf_counter()-tic:.2f} s',
           f'Max IK residual: {residual:.3e} m', '']
    for split in ('train','calibration','test'):
        r=[x for x in manifest if x['split']==split]
        lines.append(f'{split}: {len(r)//2} pairs, {sum(x["samples"] for x in r)} samples, '
                     f'{sum(x["active_samples"] for x in r)} active, {sum(x["fault_samples"] for x in r)} fault')
    for condition in ('nominal','topa'):
        r=[x for x in manifest if x['condition']==condition]
        vals=np.array([x['rms_mm'] for x in r]); peaks=np.array([x['peak_mm'] for x in r])
        lines.append(f'{condition}: trial RMS median {np.median(vals):.3f} mm, '
                     f'range [{vals.min():.3f}, {vals.max():.3f}]; max peak {peaks.max():.3f} mm')
    lines.append(f'TOPA trials with zero sampled unresolved fault: {sum(x["fault_samples"]==0 for x in manifest if x["condition"]=="topa")}')
    lines.append(f'Out-of-bounds candidate resamples: {sum(x["rejected_candidates"] for x in manifest if x["condition"]=="topa")}')
    (out/'summary.txt').write_text('\n'.join(lines)+'\n')
    config['status']='complete'; (out/'config.json').write_text(json.dumps(config,indent=2))
    print('\n'+'\n'.join(lines)+f'\nSaved to {out}',flush=True)

if __name__=='__main__':
    main()
