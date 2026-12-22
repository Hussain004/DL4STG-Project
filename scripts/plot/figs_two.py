"""Two-ball results for the final report. Run from the repo root:  PAPER_DIR=reports/final/figs python3 scripts/plot/figs_two.py
Reads results6/*.npz (events: p, ell_cond, ell_actual, T, t1, valid, A[8], F[8], tot[8], nunres), writes
  fig30_two_ball.pdf        three panels: F at h=8 for p=0 and p=0.5 (dots = seeds), and 24k -> 72k steps at p=0
  reports/final/tab_two.tex  the table of the report (so every number comes from the result files)
  reports/final/two_numbers.txt  every number quoted in the text, for a hand check"""
import glob, os, numpy as np
from decimal import Decimal, ROUND_HALF_UP
from style import *                       # style.py lives next to this file; it also loads results3 (run from the repo root)

def ev2(tag): return [np.load(f)['events'] for f in sorted(glob.glob(f'results6/{tag}2_s[0-9].npz'))]
def s2(e, p): m = (e[:, 5] > 0) & (e[:, 4] >= 16) & (e[:, 0] == p); return e[m]
def f1(x): return str(Decimal(str(round(float(x), 2))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))   # same rounding as the one-ball table: 2 decimals, then half up
FH = lambda e, p, h=7: s2(e, p)[:, 6 + K + h].mean()
AH = lambda e, p, h=7: s2(e, p)[:, 6 + h].mean()

def final_tag(m):
    """72k run if there is one, else the 24k (Slot: 48k) run"""
    return (m + 'long') if ev2(m + 'long') else m

def main():
    rows = []                                                         # (model, tag, steps, events per seed)
    for m in M:
        t = final_tag(m); es = ev2(t)
        if es: rows.append((m, t, '72k' if t.endswith('long') else ('48k' if m == 'slot' else '24k'), es))
    copy = ev2('copy')[0]; const = ev2('const')[0]; ps = (0., .25, .5)
    a_ref = {p: AH(rows[0][3][0], p) for p in ps}
    out = []                                                          # numbers file
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1, 1.05], wspace=.42)); y = np.arange(len(rows))[::-1]
    for a, p, ttl in ((ax[0], 0., r'(a) $p=0$, $A=0$'), (ax[1], .5, r'(b) $p=0.5$, $A=%s$' % f1(a_ref[.5]))):
        cl = FH(copy, p); a.axvline(cl, color=AGREY, lw=1, ls=(0, (4, 3))); a.text(cl, len(rows) - .45, 'copy-last', ha='center', va='bottom', fontsize=8, color=INK2)
        for yi, (m, t, st, es) in zip(y, rows):
            v = np.array([FH(e, p) for e in es]); a.plot([v.min(), v.max()], [yi, yi], color=COL[m], lw=2.2, alpha=.35, solid_capstyle='round')
            a.scatter(v, [yi] * len(v), s=20, color=COL[m], zorder=3, lw=0); a.plot([v.mean()] * 2, [yi - .3, yi + .3], color=INK, lw=1.2, zorder=4)
            a.text(v.max() + (2.2 if p == 0 else 1.3), yi, f1(v.mean()), va='center', fontsize=8, color=INK2)
        a.set_title(ttl, fontsize=9.5, pad=14); a.set_xlabel(r'$F$ at $h=8$', fontsize=9); a.set_ylim(-.6, len(rows) - .1); a.tick_params(labelsize=8, length=2); a.grid(axis='y', visible=False)
    ax[0].set_yticks(y); ax[0].set_yticklabels([f'{NAME[m]} {st}' + (f' ({len(es)})' if len(es) != 3 else '') for m, t, st, es in rows], fontsize=8); ax[1].set_yticks([])
    ax[0].set_xlim(0, 100); ax[0].set_xticks([0, 25, 50, 75, 100]); ax[1].set_xlim(0, 52); ax[1].set_xticks([0, 20, 40]); ax[1].spines['left'].set_visible(False)
    b = ax[2]; ends = []                                              # panel (c): the same models at 24k and at 72k steps
    for m in ['gru', 'tfull', 'ssm', 't16', 't8']:
        a24, a72 = ev2(m), ev2(m + 'long')
        if a24 and a72:
            v0, v1 = np.mean([FH(e, 0.) for e in a24]), np.mean([FH(e, 0.) for e in a72]); b.plot([0, 1], [v0, v1], color=COL[m], lw=1.8, marker='o', ms=3.5); ends.append((m, v0, v1))
    for side, idx, ha, dx in ((0, 1, 'right', -.07), (1, 2, 'left', .07)):
        ys = sorted(((e[idx], e[0]) for e in ends)); last = -1e9; yy = {}
        for v, m in ys: last = max(v, last + 6.5); yy[m] = last
        sh = np.mean([v - yy[m] for v, m in ys]); [b.text(side + dx, yy[m] + sh, (f'{NAME[m]} {f1(v)}' if side == 0 else f'{f1(v)} {NAME[m]}'), ha=ha, va='center', fontsize=8, color=INK2) for v, m in ys]
    b.set_xlim(-.9, 1.9); b.set_ylim(-3, 85); b.set_xticks([0, 1]); b.set_xticklabels(['24k steps', '72k steps'], fontsize=8.5); b.set_yticks([0, 40, 80]); b.tick_params(labelsize=8, length=2); b.grid(False)
    b.set_title(r'(c) $F$ at $h=8$, $p=0$', fontsize=9.5, pad=14); b.spines['bottom'].set_visible(False); b.tick_params(axis='x', length=0)
    os.makedirs('reports/final/figs', exist_ok=True); fig.savefig('reports/final/figs/fig30_two_ball.pdf', bbox_inches='tight', pad_inches=.03); plt.close(fig); print('saved fig30_two_ball')

    # ---- table (generated) and the numbers quoted in the text
    T = '\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & $p=0$ & $p=0.25$ & $p=0.5$ \\\\\n\\midrule\n'
    T += '$A$ (exact) & ' + ' & '.join(f1(a_ref[p]) for p in ps) + ' \\\\\n\\midrule\n'
    T += 'Copy-last & ' + ' & '.join(f1(FH(copy, p)) for p in ps) + ' \\\\\nConst.\\ velocity & ' + ' & '.join(f1(FH(const, p)) for p in ps) + ' \\\\\n\\midrule\n'
    for m, t, st, es in rows:
        cells = []
        for p in ps:
            v = np.array([FH(e, p) for e in es]); cells.append(f1(v.mean()) + (f' $\\pm$ {f1(v.std())}' if len(v) > 1 else ''))
        T += f'{NAME[m]}, {st}' + (f' ({len(es)} seed' + ('s' if len(es) > 1 else '') + ')' if len(es) != 3 else '') + ' & ' + ' & '.join(cells) + ' \\\\\n'
    T += '\\bottomrule\n\\end{tabular}\n'; open('reports/final/tab_two.tex', 'w').write(T)
    for m, t, st, es in rows:
        for p in ps:
            v = np.array([FH(e, p) for e in es]); tot = np.array([s2(e, p)[:, 6 + 7].mean() + FH(e, p) for e in es]); out.append(f'{m:6s} {st} p={p:<4} seeds={len(es)} F_h8 mean {v.mean():.2f} sd {v.std():.2f} per-seed {np.round(v, 2).tolist()}  tot/A {tot.mean() / a_ref[p] if a_ref[p] else float("nan"):.3f}')
    for m in ['gru', 'tfull', 'ssm', 't16', 't8']:
        a24, a72 = ev2(m), ev2(m + 'long')
        if a24 and a72: out.append(f'{m:6s} 24k seed0 -> 72k mean at p=0: {FH(a24[0], 0.):.2f} -> {np.mean([FH(e, 0.) for e in a72]):.2f}  ratio {FH(a24[0], 0.) / np.mean([FH(e, 0.) for e in a72]):.2f}')
    for p in ps: out.append(f'copy-last F h8 p={p}: {FH(copy, p):.2f}  const {FH(const, p):.2f}  A {a_ref[p]:.2f}  events {len(s2(copy, p))}')
    T = '\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & $p=0$ & $p=0.25$ & $p=0.5$ \\\\\n\\midrule\n'
    for m in M:
        es = ev2(m)
        if es: T += NAME[m] + (', 48k' if m == 'slot' else ', 24k') + ' & ' + ' & '.join(f1(FH(es[0], p)) for p in ps) + ' \\\\\n'
    T += '\\bottomrule\n\\end{tabular}\n'; open('reports/final/tab_two24.tex', 'w').write(T)
    open('reports/final/two_numbers.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))


def seed_table():
    """per-seed F at h=8: one ball (p=0.5 no cue, p=0.5 any cue lag) and two balls (p=0, p=0.5). Also prints which pairs of models have disjoint seed ranges."""
    def one(e, cue):
        m = (e[:, 5] > 0) & (e[:, 4] >= 16) & (e[:, 0] == .5) & ((e[:, 1] > 0) if cue else (e[:, 1] == 0)); return e[m][:, 6 + K + 7].mean()
    cols = [('one ball, $p=0.5$, no cue', lambda m: [one(e, False) for e in EV[m]]),
            ('one ball, $p=0.5$, cue', lambda m: [one(e, True) for e in EV[m]]),
            ('two balls, $p=0$', lambda m: [FH(e, 0.) for e in ev2(final_tag(m))]),
            ('two balls, $p=0.5$', lambda m: [FH(e, .5) for e in ev2(final_tag(m))])]
    T = '\\begin{table}[!ht]\n\\caption{Failure $F$ at $h=8$ for every seed (seed 0, 1, 2). One-ball models: 24k steps (Slot 48k). Two-ball models: 72k steps.}\n\\label{tab:seeds}\n\\centering\n\\footnotesize\n\\begin{tabular}{@{}l' + 'c' * len(cols) + '@{}}\n\\toprule\nModel & ' + ' & '.join(c for c, _ in cols) + ' \\\\\n\\midrule\n'
    rng = {c: {} for c, _ in cols}
    for m in M:
        cells = []
        for c, fn in cols:
            v = fn(m); rng[c][m] = (min(v), max(v)) if v else None; cells.append(' / '.join(f1(x) for x in v))
        T += NAME[m] + ' & ' + ' & '.join(cells) + ' \\\\\n'
    T += '\\bottomrule\n\\end{tabular}\n\\end{table}\n'; open('reports/final/tab_seeds.tex', 'w').write(T)
    for c, _ in cols:
        dis = [(NAME[a], NAME[b]) for i, a in enumerate(M) for b in M[i + 1:] if rng[c][a] and rng[c][b] and (rng[c][a][1] < rng[c][b][0] or rng[c][b][1] < rng[c][a][0])]
        ov = [(NAME[a], NAME[b]) for i, a in enumerate(M) for b in M[i + 1:] if rng[c][a] and rng[c][b] and not (rng[c][a][1] < rng[c][b][0] or rng[c][b][1] < rng[c][a][0])]
        print(c, 'OVERLAPPING seed ranges:', ov)

if __name__ == '__main__':
    main(); seed_table()
