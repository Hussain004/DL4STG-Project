"""python3 scripts/carla/analyze_carla.py RESULTS.npz [more.npz ...] > results_carla/analysis_carla.txt        (numpy only)
Closed-loop outcomes from replay.py (or kin_replay.py). Planners: never (no brake), vis (a car that only looks at the current frame), mu (oracle: exact forecast mu*),
true (clairvoyant: the true next 8 frames), and the trained models s_KEYc_sSEED (mean +- sd over seeds). Model and oracle planners also look at the current frame (replay.combined).
Rates per scenario p. Collision rate is over the episodes where the pedestrian goes on. Yield, stop and delay are over the episodes where it turns back.
EXTRA = collisions of a model that the oracle avoids in the same episode (memory failure F). The oracle's own collisions are forced by ambiguity and by the 0.8 s forecast horizon.
summary() is also used by tab_carla.py and by the figure script, so the table, the figure and this text always agree."""
import sys, re, warnings
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import scene as sc

NAME = dict(gru='GRU', tfull='TF-full', ssm='SSM', t16='TF-16', t8='TF-8', slot='Slot', gruss='GRU+SS')
FIXED = {'never': 'No braking', 'vis': 'Looks only', 'mu': 'Oracle', 'true': 'Clairvoyant'}
T_END = (sc.L - 1) * sc.DT + 4.0
METRICS = ['collisions', 'impact', 'yield', 'stops', 'delay', 'extra', 'peak_decel', 'min_gap']


def load(paths):
    R = [np.load(p) for p in paths]; return R, list(R[0]['planners']), list(R[0]['cols'])


def stack(R, planners, cols):
    """-> dict of (N, P) arrays over all episodes of all files, plus go, p, delay."""
    ci = {c: i for i, c in enumerate(cols)}; M = {c: [] for c in cols[2:]}; go, p, delay = [], [], []
    nj = planners.index('never')
    for r in R:
        N, P = len(r['p']), len(planners); A = {c: np.full((N, P), np.nan) for c in cols[2:]}
        for row in r['rows']:
            for c in cols[2:]: A[c][int(row[0]), int(row[1])] = row[ci[c]]
        tp = A['t_pass']; delay.append(np.where(np.isnan(tp), T_END, tp) - tp[:, nj][:, None]); go.append(r['go']); p.append(r['p'])
        for c in cols[2:]: M[c].append(A[c])
    return {c: np.concatenate(v) for c, v in M.items()}, np.concatenate(go), np.concatenate(p), np.concatenate(delay)


def groups(planners):
    g = {}
    for j, nm in enumerate(planners):
        m = re.match(r's_(\w+?)c?_s(\d+)$', nm); key = NAME.get(m.group(1), m.group(1)) if m else FIXED.get(nm, nm); g.setdefault(key, []).append(j)
    return g


def summary(paths):
    """{p: {group: {metric: (mean over seeds, sd over seeds, per-seed list)}}} plus counts. Metrics in percent, m/s, s or m as in the printed table."""
    R, planners, cols = load(paths); M, go, p, delay = stack(R, planners, cols); G = groups(planners); oj = planners.index('mu'); out = {}
    for pv in (0., .25, .5):
        sel = p == pv; g1, g0 = sel & (go == 1), sel & (go == 0); out[pv] = dict(n=int(sel.sum()), n_go=int(g1.sum()), n_back=int(g0.sum()), groups={})
        for key, js in G.items():
            def per(fn):
                v = np.array([fn(j) for j in js], float); return float(np.nanmean(v)), (float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.), v.tolist()
            col_ = lambda j: M['collided'][g1, j] == 1
            d = dict(collisions=per(lambda j: 100 * np.nanmean(M['collided'][g1, j])) if g1.any() else (np.nan, 0., []),
                     impact=per(lambda j: np.nanmean(M['v_impact'][g1, j]) if col_(j).any() else np.nan),
                     **{'yield': per(lambda j: 100 * np.mean(M['braked_frames'][g0, j] > 0)) if g0.any() else (np.nan, 0., [])},
                     stops=per(lambda j: 100 * np.nanmean(M['stopped'][g0, j])) if g0.any() else (np.nan, 0., []),
                     delay=per(lambda j: np.nanmean(delay[g0, j])) if g0.any() else (np.nan, 0., []),
                     extra=per(lambda j: 100 * np.mean(col_(j) & (M['collided'][g1, oj] == 0))) if (g1.any() and key in NAME.values()) else (np.nan, 0., []),
                     peak_decel=per(lambda j: np.nanmean(M['peak_decel'][sel, j])), min_gap=per(lambda j: np.nanmean(M['min_gap'][sel, j])))
            out[pv]['groups'][key] = d
    out['check'] = dict(max_dev_px=float(np.nanmax(np.where(M['collided'] == 1, np.nan, M['max_dev_px']))), sensor_agree=float(100 * np.mean(M['sensor_hit'][~np.isnan(M['max_dev_px'])] == M['collided'][~np.isnan(M['max_dev_px'])])),
                        n_episodes=len(p), seeds=len([j for j in G.get('GRU', [])]))
    return out


def main():
    S = summary(sys.argv[1:]); n = [S[pv]['n'] for pv in (0., .25, .5)]
    print(f'Closed loop in CARLA. {sum(n)} episodes ({n[0]}/{n[1]}/{n[2]} at p = 0/.25/.5), ego cruise {sc.V0} m/s, TAU {sc.TAU}.')
    print('collisions: % of episodes where the pedestrian goes on. impact: mean ego speed at impact (m/s). yield: % of turn-back episodes where the planner raised a brake command at all.')
    print('stops: % of turn-back episodes where the car stopped (< 0.5 m/s) before the line. delay: mean extra time (s) to reach the line in turn-back episodes.')
    print('extra: % of go-on episodes where the model collides and the oracle does not (memory failure). mean +- sd over seeds when a group has several.\n')
    f = lambda v, w=5, d=1: f'{v[0]:{w}.{d}f} ± {v[1]:{w - 1}.{d}f}'
    for pv in (0., .25, .5):
        s = S[pv]; print(f'== p = {pv}   (go-on {s["n_go"]}, turn-back {s["n_back"]})')
        print(f'  {"planner":13s} {"collisions %":>14s} {"impact m/s":>11s} {"yield %":>14s} {"stops %":>14s} {"delay s":>12s} {"extra %":>12s} {"min gap m":>10s}')
        for key, d in s['groups'].items():
            print(f'  {key:13s} {f(d["collisions"]):>14s} {f(d["impact"], 4, 2):>11s} {f(d["yield"]):>14s} {f(d["stops"]):>14s} {f(d["delay"], 4, 2):>12s} {f(d["extra"]):>12s} {f(d["min_gap"], 4, 2):>10s}')
        print()
    def vd(a, b):
        """Seed ranges of group a against group b (lists of per-seed values): the report rule, a difference counts only when the ranges are disjoint."""
        a, b = [x for x in a if x == x], [x for x in b if x == x]
        if not a or not b: return 'n/a'
        return 'above (disjoint)' if min(a) > max(b) else 'below (disjoint)' if max(a) < min(b) else 'overlap, no claim'
    print('seed-range checks (3 seeds against 3 seeds, or 3 seeds against the single oracle value):')
    for pv, mt, lab in ((0., 'collisions', 'collisions %'), (.25, 'stops', 'stops %'), (.5, 'stops', 'stops %'), (.5, 'delay', 'delay s'), (.5, 'yield', 'yield %')):
        g = S[pv]['groups']; o = g['Oracle'][mt][2]
        print(f'  p={pv}, {lab}: ' + '; '.join(f'{k} {vd(d[mt][2], o)}' for k, d in g.items() if k in NAME.values() and k != 'GRU+SS') + f'; GRU+SS vs GRU {vd(g["GRU+SS"][mt][2], g["GRU"][mt][2])}')
    print()
    c = S['check']; print('consistency: walker readback against the script in runs without a collision (the car pushes the walker after an impact), worst deviation', round(c['max_dev_px'], 3), 'px; CARLA collision sensor agrees with the geometric test in', f"{c['sensor_agree']:.1f}% of runs")


if __name__ == '__main__':
    main()
