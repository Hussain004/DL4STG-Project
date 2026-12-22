"""python3 scripts/main/analyze_seeds.py -> per-seed values and mean±sd of key F numbers (cue-free-weight models, tag 'c')."""
import numpy as np, os
M = ['gru', 'tfull', 't8', 't16', 'ssm', 'slot']; K = 8
A = lambda e: e[:, 6:6 + K]; F = lambda e: e[:, 6 + K:6 + 2 * K]
def sel(e, p, ell, T=(0, 999)):
    m = (e[:, 5] > 0) & (e[:, 4] >= 16) & (e[:, 0] == p) & (e[:, 1] == ell) & (e[:, 3] >= T[0]) & (e[:, 3] < T[1]); return e[m]
cued = [2, 4, 8, 12, 16, 24, 32, 48]
S = {  # name -> fn(e)
 'F h8 p=.5 nocue': lambda e: F(sel(e, .5, 0))[:, 7].mean(),
 'F h8 p=0  nocue': lambda e: F(sel(e, 0., 0))[:, 7].mean(),
 'extra F (p.5-p0)': lambda e: F(sel(e, .5, 0))[:, 7].mean() - F(sel(e, 0., 0))[:, 7].mean(),
 'F h8 p=.5 T16-31': lambda e: F(sel(e, .5, 0, (16, 32)))[:, 7].mean(),
 'F h8 p=.5 T32+': lambda e: F(sel(e, .5, 0, (32, 999)))[:, 7].mean(),
 'F cued mean(lag2-48)': lambda e: np.mean([F(sel(e, .5, l)).mean() for l in cued]),
 'F cued lag48': lambda e: F(sel(e, .5, 48)).mean(),
}
print('A h8 p=.5 nocue =', f'{A(sel(np.load("results3/gruc_s0.npz")["events"], .5, 0))[:, 7].mean():.2f}')
for k, fn in S.items():
    print(f'\n== {k}'); print(f'  {"model":6s} {"seeds":>5s}  per-seed (0,1,2)            mean   sd')
    for m in M:
        v = []
        for s in range(3):
            f = f'results3/{m}c_s{s}.npz'; v.append(fn(np.load(f)['events']) if os.path.exists(f) else np.nan)
        g = [x for x in v if x == x]
        print(f'  {m:6s} {len(g):5d}  ' + ' '.join(f'{x:6.2f}' for x in v) + f'   {np.mean(g):6.2f} {np.std(g, ddof=1) if len(g) > 1 else float("nan"):5.2f}')
