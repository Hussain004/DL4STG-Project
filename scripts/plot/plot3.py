"""python3 scripts/plot/plot3.py [SUF] -> figs3/summary_SUF.png. 4 panels, cue-free models (plus ssm / slot when their npz exist). F, A at h=8 unless stated."""
import sys, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SUF = sys.argv[1] if len(sys.argv) > 1 else 'c'
M = [m for m in ['gru', 'tfull', 't8', 't16', 'ssm', 'slot'] if os.path.exists(f'results3/{m}{SUF}_s0.npz')]
E = {m: [np.load(f'results3/{m}{SUF}_s{i}.npz')['events'] for i in range(3) if os.path.exists(f'results3/{m}{SUF}_s{i}.npz')] for m in M}; K = 8
def band(a, m, fn, x):  # mean line + min-max band over seeds
    v = np.array([fn(e) for e in E[m]]); a.plot(x, v.mean(0), color=col[m], marker='o', label=f'{name[m]} (n={len(v)})')
    if len(v) > 1: a.fill_between(x, v.min(0), v.max(0), color=col[m], alpha=.2)
A = lambda e: e[:, 6:6 + K]; F = lambda e: e[:, 6 + K:6 + 2 * K]
def sel(e, p, ell, T=(0, 999)):
    m = (e[:, 5] > 0) & (e[:, 4] >= 16) & (e[:, 0] == p) & (e[:, 1] == ell) & (e[:, 3] >= T[0]) & (e[:, 3] < T[1]); return e[m]
col = dict(gru='C0', tfull='C1', t8='C3', t16='C4', ssm='C2', slot='C5'); name = dict(gru='GRU', tfull='TF-full', t8='TF-8', t16='TF-16', ssm='SSM', slot='slot')
bins = [(1, 4), (4, 8), (8, 16), (16, 32), (32, 99)]; bl = ['1-3', '4-7', '8-15', '16-31', '32+']; ells = [0, 2, 4, 8, 12, 16, 24, 32, 48]
fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
h = np.arange(1, K + 1); e0 = E[M[0]][0]
ax[0].plot(h, A(sel(e0, .5, 0)).mean(0), 'k--', lw=2, label='A (p=.5)')
for m in M: band(ax[0], m, lambda e: F(sel(e, .5, 0)).mean(0), h)
ax[0].set(title='no cue, p=.5: ambiguity vs memory error by horizon', xlabel='horizon h (frames ahead)', ylabel='error (sum sq.)'); ax[0].legend(fontsize=7)
for a, p in ((ax[1], 0.), (ax[2], .5)):
    for m in M: band(a, m, lambda e: np.array([F(sel(e, p, 0, b))[:, 7].mean() for b in bins]), np.arange(5))
    if p: a.plot(range(5), [A(sel(e0, p, 0, b))[:, 7].mean() for b in bins], 'k--', label='A')
    a.set(xticks=range(5), xticklabels=bl, xlabel='hiding time T (frames)', ylabel='F at h=8', title=f'no cue, p={p}: F vs occlusion length' + (' (control, A=0)' if p == 0 else ''))
ax[1].legend(fontsize=7)
for m in M: band(ax[3], m, lambda e: np.array([F(sel(e, .5, l)).mean() for l in ells]), np.arange(len(ells)))
ax[3].plot(range(len(ells)), [A(sel(e0, .5, l)).mean() for l in ells], 'k--', label='A'); ax[3].set(xticks=range(len(ells)), xticklabels=['none' if l == 0 else l for l in ells], xlabel='cue lag (frames before hiding)', ylabel='F (mean over h)', title='p=.5: use of a cue (A=0 once cued)'); ax[3].legend(fontsize=7)
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); os.makedirs('figs3', exist_ok=True); plt.savefig(f'figs3/summary_{SUF}_seeds.png', dpi=130); print('saved figs3/summary_%s_seeds.png' % SUF, M)
