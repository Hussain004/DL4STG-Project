"""python3 scripts/main/analyze_drive.py [TAU] > results3/analysis_drive.txt      (needs results3/drive/*.npz from evaluate_drive.py)
Yield planner. Rule: yield iff the strongest far-side ball mass over the 8 forecast frames (in balls) is >= TAU (default .25: a collision costs 3 unnecessary stops).
Collision = no yield and the pedestrian goes on. Unnecessary stop = yield and the pedestrian turns back.
The ORACLE planner applies the same rule to the exact forecast mu*. Its errors are forced by ambiguity (A): no model can avoid them. Errors a model makes that the oracle does not make are memory failure (F).
Rates are over events (valid, t1 >= 16), mean +- sd over seeds."""
import sys, os, numpy as np
M = ['gru', 'tfull', 'ssm', 't16', 't8', 'slot']; NAME = dict(gru='GRU', tfull='TF-full', ssm='SSM', t16='TF-16', t8='TF-8', slot='Slot'); K = 8
SCEN = {'p0': ('p = 0, no cue', lambda g: (g[:, 0] == 0) & (g[:, 1] == 0)), 'p25': ('p = 0.25, no cue', lambda g: (g[:, 0] == .25) & (g[:, 1] == 0)),
        'p50': ('p = 0.5, no cue', lambda g: (g[:, 0] == .5) & (g[:, 1] == 0)), 'cue': ('p = 0.5, cue shown', lambda g: (g[:, 0] == .5) & (g[:, 1] > 0))}
def load(m): return [np.load(f'results3/drive/{m}c_s{s}.npz')['events'] for s in range(3) if os.path.exists(f'results3/drive/{m}c_s{s}.npz')]
def rows(e): return e[(e[:, 5] > 0) & (e[:, 4] >= 16)]
def score(g, src): return g[:, 9 + 2 * K * src: 9 + 2 * K * src + K].max(1)         # src 0 = mu* (oracle), 1 = true frames, 2 = model forecast
def decide(g, tau):
    z = g[:, 6] == 1; ym, yo = score(g, 2) >= tau, score(g, 0) >= tau; em, eo = np.where(z, ~ym, ym), np.where(z, ~yo, yo)
    return dict(col=(z & ~ym).mean(), stop=(~z & ym).mean(), colo=(z & ~yo).mean(), stopo=(~z & yo).mean(), both=(em & eo).mean(), only=(em & ~eo).mean(), saved=(~em & eo).mean(),
                onlycol=(z & ~ym & yo).mean(), onlystop=(~z & ym & ~yo).mean(), F8=g[:, 8].mean(), A8=g[:, 7].mean(), n=len(g))
def tab(tau, m, sc):                                                                # per-seed list of decide() dicts
    return [decide(g[SCEN[sc][1](g)], tau) for g in map(rows, load(m))]
def ms(L, k): v = np.array([d[k] for d in L]) * 100; return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.)
if __name__ == '__main__':
    tau = float(sys.argv[1]) if len(sys.argv) > 1 else .25
    print(f'Yield planner, TAU = {tau}: yield iff the strongest far-side forecast mass over h = 1..{K} is >= TAU balls. Rates in % of events, mean +- sd over seeds.\n')
    for sc, (title, _) in SCEN.items():
        base = tab(tau, 'gru', sc); print(f'== {title}  (events per seed {base[0]["n"]}, A at h=8: {np.mean([d["A8"] for d in base]):.1f})')
        print(f'  {"oracle (mu*)":13s} collisions {ms(base, "colo")[0]:5.1f}   unnecessary stops {ms(base, "stopo")[0]:5.1f}      <- forced by ambiguity')
        print(f'  {"model":13s} {"collisions":>16s} {"unnec. stops":>16s} {"only the model":>16s}   (extra collisions, extra stops)    F at h=8')
        for m in M:
            L = tab(tau, m, sc); c, s_, o = ms(L, 'col'), ms(L, 'stop'), ms(L, 'only')
            print(f'  {NAME[m]:13s} {c[0]:7.1f} ± {c[1]:5.1f}  {s_[0]:7.1f} ± {s_[1]:5.1f}  {o[0]:7.1f} ± {o[1]:5.1f}     ({ms(L, "onlycol")[0]:5.1f}, {ms(L, "onlystop")[0]:5.1f})            {np.mean([d["F8"] for d in L]):6.2f}')
        print()
