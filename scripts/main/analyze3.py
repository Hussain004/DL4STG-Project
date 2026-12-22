"""python3 scripts/main/analyze3.py -> tables on stdout, figures in figs3/. Events cols: p, ell_cond, ell_actual, T, t1, valid, A[8], F[8], tot[8]."""
import numpy as np, os
import sys
SUF = sys.argv[1] if len(sys.argv) > 1 else ''   # 'c' = cue-free-weight models
M = ['gru', 'tfull', 't8', 't16', 'ssm', 'slot']; K = 8
E = {m: np.load(f'results3/{m}{SUF}_s0.npz')['events'] for m in M}
A = lambda e: e[:, 6:6 + K]; F = lambda e: e[:, 6 + K:6 + 2 * K]; TOT = lambda e: e[:, 6 + 2 * K:6 + 3 * K]
def sel(e, p=None, ell=None, T=None):
    m = (e[:, 5] > 0) & (e[:, 4] >= 16)
    if p is not None: m &= e[:, 0] == p
    if ell is not None: m &= e[:, 1] == ell
    if T is not None: m &= (e[:, 3] >= T[0]) & (e[:, 3] < T[1])
    return e[m]
fm = lambda v: ' '.join(f'{x:6.2f}' for x in v)
print('=== 1. NO CUE, by p: A (same for all models) and F per model, h=1..8')
for p in (0., .25, .5):
    print(f'p={p}  n={len(sel(E["gru"], p, 0))}'); print('  A     ', fm(A(sel(E['gru'], p, 0)).mean(0)))
    for m in M: print(f'  F {m:6s}', fm(F(sel(E[m], p, 0)).mean(0)))
print('\n=== 2. NO CUE, p=0 (no ambiguity): F by hiding time T (mean over h=1..8 and at h=8)')
bins = [(1, 4), (4, 8), (8, 16), (16, 32), (32, 99)]
for m in M:
    print(f'  {m:6s}', ' | '.join(f'T{a}-{b-1}: {F(sel(E[m],0.,0,(a,b))).mean():5.2f}/{F(sel(E[m],0.,0,(a,b)))[:,7].mean():5.2f} (n={len(sel(E[m],0.,0,(a,b)))})' for a, b in bins))
print('\n=== 3. NO CUE, p=.5: F and A (mean over h=1..8) by T')
for m in M:
    print(f'  {m:6s}', ' | '.join(f'T{a}-{b-1}: F {F(sel(E[m],.5,0,(a,b))).mean():5.2f} A {A(sel(E[m],.5,0,(a,b))).mean():5.2f}' for a, b in bins))
print('\n=== 4. CUE USE, p=.5: F (mean over h) by cue lag; A is 0 whenever a cue was given (up to a 2nd passage within 8 frames)')
ells = [0, 2, 4, 8, 12, 16, 24, 32, 48]
print('  ell     ', ' '.join(f'{l:6d}' for l in ells))
print('  A       ', ' '.join(f'{A(sel(E["gru"],.5,l)).mean():6.2f}' for l in ells))
for m in M: print(f'  F {m:6s}', ' '.join(f'{F(sel(E[m],.5,l)).mean():6.2f}' for l in ells))
print('\n=== 5. F / (A+F) at h=8, p=.5, by ell (fraction of the error that is memory failure)')
for m in M: print(f'  {m:6s}', ' '.join(f'{F(sel(E[m],.5,l))[:,7].mean()/(A(sel(E[m],.5,l))[:,7].mean()+F(sel(E[m],.5,l))[:,7].mean()):6.2f}' for l in ells))
print('\n=== 6. cue lag vs T at p=.5, F at h=8 for GRU: rows ell, cols T bins (short T / long ell is the memory-vs-ambiguity corner)')
for m in ('gru', 'tfull', 't8'):
    print(' ', m)
    for l in (4, 8, 16, 32, 48): print(f'    ell={l:2d}', ' '.join(f'{F(sel(E[m],.5,l,(a,b)))[:,7].mean() if len(sel(E[m],.5,l,(a,b)))>20 else float("nan"):7.2f}' for a, b in bins), ' n=', [len(sel(E[m],.5,l,(a,b))) for a, b in bins])
print('\n=== 7. wrong-branch check, no cue p=.5: tot/(A) at h=8 (1 = model is as good as a perfect mixture; ~2 = commits to one branch)')
for m in M: print(f'  {m:6s}', f'{TOT(sel(E[m],.5,0))[:,7].mean():.2f} vs A {A(sel(E[m],.5,0))[:,7].mean():.2f}')
