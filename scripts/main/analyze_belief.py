"""python3 scripts/main/analyze_belief.py  -> results3/analysis_belief.txt     Tables for the belief metrics and the position/velocity probe (results3/belief/*.npz from evaluate_belief.py).
Same rows as every other table: valid events with t1 >= 16. Means over seeds, the spread is the seed standard deviation. Horizon h=8 unless stated."""
import os, numpy as np
M = ['gru', 'tfull', 'ssm', 't16', 't8', 'slot', 'slotu']; NAME = dict(gru='GRU', tfull='TF-full', ssm='SSM', t16='TF-16', t8='TF-8', slot='Slot', slotu='Slot, cue cell unmasked')
K = 8; COLS = dict(tv=0, ph=1, phf=2, mP=3, mM=4, mY=5, ok=6, orc=7); TB = [(1, 8), (8, 16), (16, 24), (24, 32), (32, 64)]
col = lambda e, k, h=K: e[:, 7 + COLS[k] * K + h - 1]
def load(m): return [np.load(f) for f in (f'results3/belief/{m}c_s{s}.npz' for s in range(3)) if os.path.exists(f)]
D = {m: load(m) for m in M}; D = {m: v for m, v in D.items() if v}
def rows(e, p=None, cue=None, T=None):
    k = (e[:, 5] > 0) & (e[:, 4] >= 16)
    if p is not None: k &= e[:, 0] == p
    if cue == 'none': k &= e[:, 1] == 0
    elif cue == 'short': k &= (e[:, 1] > 0) & (e[:, 1] <= 16)
    elif cue == 'long': k &= e[:, 1] >= 24
    if T is not None: k &= (e[:, 3] >= T[0]) & (e[:, 3] < T[1])
    return e[k]
def ms(vals, f='{:.2f}'):
    v = np.array(vals); return (f + ' +- ' + f).format(np.nanmean(v), np.nanstd(v)) if len(v) > 1 else f.format(v[0])
out = []; P = lambda *a: out.append(' '.join(str(x) for x in a))
P('Belief metrics on the 8 forecast frames made at t* = t1-1 (ball hidden). Seeds per model:', {NAME[m]: len(v) for m, v in D.items()})
P('TV = belief error (0 = the forecast puts the ball exactly where the posterior does, 1 = no overlap). phantom = forecast ball mass where the posterior is zero, in balls.')
P('found = forecast ball within 3 px of the true ball (pilot rule). The oracle row is the same rule on mu*: below 1 whenever the branch is unknown, since a two-branch mean has its centroid between the branches.\n')
CONDS = [('no cue, p=0', 0., 'none'), ('no cue, p=.5', .5, 'none'), ('cue lag<=16, p=.5', .5, 'short'), ('cue lag>=24, p=.5', .5, 'long')]
for k, title in (('tv', 'belief error TV, h=8'), ('ph', 'phantom mass (balls), h=8'), ('ok', 'found the ball, h=8')):
    P(f'--- {title}'); P(f'{"":26s}' + ''.join(f'{c[0]:>22s}' for c in CONDS))
    if k == 'ok': P(f'{"oracle (mu*)":26s}' + ''.join(f'{np.nanmean(col(rows(D["gru"][0]["events"], p, cue), "orc")):22.2f}' for _, p, cue in CONDS))
    for m, zs in D.items(): P(f'{NAME[m]:26s}' + ''.join(f'{ms([np.nanmean(col(rows(z["events"], p, cue), k)) for z in zs]):>22s}' for _, p, cue in CONDS))
    P()
P('--- found the ball at p=0 (A=0: every miss is failure), all cue conditions pooled, by hidden time T. h=4 / h=8')
P(f'{"":26s}' + ''.join(f'{f"T {a}-{b - 1}":>18s}' for a, b in TB))
P(f'{"n events (seed 0)":26s}' + ''.join(f'{len(rows(D["gru"][0]["events"], 0., None, t)):18d}' for t in TB))
for m, zs in D.items(): P(f'{NAME[m]:26s}' + ''.join(f'{np.mean([np.nanmean(col(rows(z["events"], 0., None, t), "ok", 4)) for z in zs]):9.2f}/{np.mean([np.nanmean(col(rows(z["events"], 0., None, t), "ok")) for z in zs]):<8.2f}' for t in TB))
P()
P('--- linear probe from the memory state at t*: TEST RMSE by hidden time T (one fit over all T and all p, ridge strength chosen on validation)')
P('targets: x, y (px), vx, vy (px/frame) of the ball at the last frame before it went behind the wall, and the frames hidden so far. "mean only" = predict the train mean (no memory at all).')
for j, tn in enumerate(['entry x (px)', 'entry y (px)', 'entry vx (px/frame)', 'entry vy (px/frame)', 'frames hidden']):
    P(f'  {tn}'); P(f'{"":26s}' + ''.join(f'{f"T {a}-{b - 1}":>11s}' for a, b in TB) + f'{"all T":>11s}')
    def rm(z, base=False):
        pb, T = z['probe'], z['probe_T']; t = ~np.isnan(pb[:, 0, 1]); y, yh, T = pb[t, j, 0], pb[t, j, 1], T[t]
        if base: yh = np.full_like(y, pb[~t, j, 0].mean())
        return [np.sqrt(((y[b] - yh[b]) ** 2).mean()) for b in [(T >= a) & (T < c) for a, c in TB] + [T > -1]]
    P(f'{"mean only":26s}' + ''.join(f'{v:11.2f}' for v in rm(D['gru'][0], True)))
    for m, zs in D.items(): P(f'{NAME[m]:26s}' + ''.join(f'{v:11.2f}' for v in np.mean([rm(z) for z in zs], 0)))
    P()
open('results3/analysis_belief.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
