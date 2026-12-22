"""python3 scripts/main/analyze6.py [SEEDS] -> tables on stdout. Two-ball world, no cue. Events cols: p, 0, -1, T, t1, valid, A[8], F[8], tot[8], nunres.
Models found in results6/ as KIND2_sSEED.npz; seeds are averaged when several exist (mean +- sd over seeds is printed for the headline row)."""
import numpy as np, os, glob
K = 8; M = ['gru', 'tfull', 't8', 't16', 'ssm', 'slot', 'grulong', 'tfulllong', 't8long', 't16long', 'ssmlong', 'slotlong']     ; BASE = ['copy', 'const']      # 'long' = 72k steps (3x)
E = {}
for m in M + BASE:
    fs = sorted(glob.glob(f'results6/{m}2_s[0-9].npz'))
    if fs: E[m] = [np.load(f)['events'] for f in fs]
A = lambda e: e[:, 6:6 + K]; F = lambda e: e[:, 6 + K:6 + 2 * K]; TOT = lambda e: e[:, 6 + 2 * K:6 + 3 * K]
def sel(e, p=None, T=None, nu=None):
    m = (e[:, 5] > 0) & (e[:, 4] >= 16)
    if p is not None: m &= e[:, 0] == p
    if T is not None: m &= (e[:, 3] >= T[0]) & (e[:, 3] < T[1])
    if nu is not None: m &= e[:, 6 + 3 * K] == nu
    return e[m]
fm = lambda v: ' '.join(f'{x:6.2f}' for x in v)
ref = next(iter(E.values()))[0]
print('events per p:', {p: len(sel(ref, p)) for p in (0., .25, .5)}, '| one unobserved passage', len(sel(ref, nu=1)), 'two', len(sel(ref, nu=2)))
print('\n=== 1. by p: A (exact, same for all models) and F per model, h=1..8 (seed mean)')
for p in (0., .25, .5):
    print(f'p={p}  n={len(sel(ref, p))}'); print('  A       ', fm(np.mean([A(sel(e, p)).mean(0) for e in E[next(iter(E))]], 0)))
    for m in E: print(f'  F {m:6s}', fm(np.mean([F(sel(e, p)).mean(0) for e in E[m]], 0)), f' (seeds {len(E[m])})')
print('\n=== 2. headline F at h=8, p=.5: mean +- sd over seeds')
for m in E: v = [F(sel(e, .5))[:, 7].mean() for e in E[m]]; print(f'  {m:6s} {np.mean(v):6.2f} +- {np.std(v):5.2f}  per seed', np.round(v, 2).tolist())
bins = [(1, 4), (4, 8), (8, 16), (16, 32), (32, 99)]
print('\n=== 3. F at h=8 by hiding time T, p=0 (pure memory) and p=.5')
for p in (0., .5):
    print(f' p={p}')
    for m in E: print(f'  {m:6s}', ' | '.join(f'T{a}-{b-1}: {np.mean([F(sel(e,p,(a,b)))[:,7].mean() for e in E[m]]):6.2f} (n={len(sel(E[m][0],p,(a,b)))})' for a, b in bins))
print('\n=== 4. F at h=8 by number of balls with an unobserved passage (1 or 2), p=.5; A in the first row')
print('  A      ', ' | '.join(f'nu={nu}: {np.mean([A(sel(e,.5,None,nu))[:,7].mean() for e in E[next(iter(E))]]):6.2f} (n={len(sel(ref,.5,None,nu))})' for nu in (1, 2)))
for m in E: print(f'  {m:6s}', ' | '.join(f'nu={nu}: {np.mean([F(sel(e,.5,None,nu))[:,7].mean() for e in E[m]]):6.2f}' for nu in (1, 2)))
print('\n=== 5. total error vs A at h=8, p=.5 (1 = as good as the exact mixture; ~2 = commits to one branch)')
for m in E: print(f'  {m:6s} tot {np.mean([TOT(sel(e,.5))[:,7].mean() for e in E[m]]):6.2f}  A {np.mean([A(sel(e,.5))[:,7].mean() for e in E[m]]):6.2f}')
