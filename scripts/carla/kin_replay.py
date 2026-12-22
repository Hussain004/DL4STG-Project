"""python3 scripts/carla/kin_replay.py PLAN.npz OUT.npz [--n N] [--planners ...] [--decel 9.0] [--ramp 0.4] [--latency 0.0]      (numpy only)
A kinematic stand-in for replay.py with the same inputs, the same output file and the same geometry (ego box against a 0.25 m walker circle, crossing line, latch).
The ego is a point mass on a line: it holds V0, and after a brake command (plus a latency) its deceleration ramps up to --decel over --ramp seconds.
Uses: (1) tests the whole pipeline and analyze_carla.py without a CARLA server, (2) cross-check of CARLA's braking (calibrate --decel and --ramp with `replay.py SPOT calib`),
(3) the fallback road simulator if CARLA cannot be used. It is NOT CARLA: say so wherever its numbers appear."""
import sys, os, argparse, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as sc
from replay import commands, combined, COLS, WALKER_R

EXT_X, EXT_Y = 1.95, 0.9                      # half length and half width of the ego box (compact car)


def run(ep, cmd, dt=0.05, decel=9.0, ramp=0.4, latency=0.0, accel=2.5):
    x, y = np.asarray(ep['x'], float), np.asarray(ep['y'], float); xl = sc.x_lane(ep['c']); ta = int(ep['t_a']); yc = float(np.interp(ta, np.arange(sc.L), y))
    w, v = sc.ego_start(ta, EXT_X), sc.V0; n = int(round(((sc.L - 1) * sc.DT + 4.0) / dt)); rec = np.zeros((n, 4)); t_brake = None; collided = False; v_imp = np.nan; t_pass = np.nan; gap_min = np.inf
    for k in range(n):
        tau = k * dt; f = min(tau / sc.DT, sc.L - 1); b = bool(cmd[min(int(f), sc.L - 1)])
        if b and t_brake is None: t_brake = tau + latency
        if not b: t_brake = None
        if t_brake is not None and tau >= t_brake: a = -decel * min(1., (tau - t_brake) / ramp)
        else: a = accel * np.clip((sc.V0 - v) / 0.5, -1, 1) if t_brake is None else 0.
        v = max(0., v + a * dt); w += v * dt
        u_p, w_p = sc.to_local(np.interp(min(f + dt / sc.DT, sc.L - 1), np.arange(sc.L), x), np.interp(min(f + dt / sc.DT, sc.L - 1), np.arange(sc.L), y), xl, yc)
        gap = np.hypot(max(abs(w_p - w) - EXT_X, 0.), max(abs(u_p - 0.) - EXT_Y, 0.)) - WALKER_R; gap_min = min(gap_min, gap)
        if gap <= 0 and not collided: collided, v_imp = True, v
        if np.isnan(t_pass) and w + EXT_X >= w_p: t_pass = tau + dt
        rec[k] = (tau + dt, w, v, gap)
    v_all = rec[:, 2]; a_all = -np.diff(v_all) / dt; i_end = len(v_all) if np.isnan(t_pass) else int(round(t_pass / dt))
    return dict(collided=int(collided), v_impact=v_imp, min_gap=gap_min, t_pass=t_pass, peak_decel=float(a_all.max()), v_min=float(v_all[:i_end].min()), stopped=int(v_all[:i_end].min() < .5),
                sensor_hit=int(collided), max_dev_px=0., braked_frames=int(np.sum(cmd[:sc.L])), rec=rec)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('plan'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=0); ap.add_argument('--planners', default='')
    ap.add_argument('--decel', type=float, default=9.0); ap.add_argument('--ramp', type=float, default=.4); ap.add_argument('--latency', type=float, default=0.); a = ap.parse_args()   # fitted to the CARLA brake test: from 5.2 m/s, 4.2 m/s after 0.3 s, 2.6 after 0.5 s, stopped at 0.8 s; a = ap.parse_args()
    plan = dict(np.load(a.plan)); names = a.planners.split(',') if a.planners else ['never', 'vis', 'mu', 'true'] + sorted(k for k in plan if k.startswith('s_'))
    plan = combined(plan, names); eff = [nm if nm in ('never', 'vis') else 'c_' + nm for nm in names]; cmds = commands(plan, eff); N = len(plan['p']) if not a.n else min(a.n, len(plan['p']))
    rows = []
    for i in range(N):
        ep = dict(x=plan['x'][i], y=plan['y'][i], c=float(plan['c'][i]), t_a=int(plan['t_a'][i]))
        for j in range(len(names)):
            r = run(ep, cmds[i, j], decel=a.decel, ramp=a.ramp, latency=a.latency); rows.append([i, j] + [r[c] for c in COLS[2:]])
    np.savez(a.out, rows=np.array(rows, float), planners=np.array(names), cols=np.array(COLS), p=plan['p'][:N], go=plan['go'][:N], t1=plan['t1'][:N], t_a=plan['t_a'][:N], T=plan['T'][:N])
    print('saved', a.out, len(rows))


if __name__ == '__main__':
    main()
