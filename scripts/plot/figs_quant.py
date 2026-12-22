"""python3 scripts/plot/figs_quant.py (from the repo root) -> presentation/figs/fig01..fig06 (png 300 dpi + pdf)"""
import sys; sys.path.insert(0, 'scripts/plot')
from style import *
per_seed = lambda m, fn: np.array([fn(e) for e in EV[m]])
def dots(ax, x, v, c, w=.16, s=40):
    ax.scatter(x + np.linspace(-w, w, len(v)) if len(v) > 1 else [x], v, s=s, color=c, edgecolor=SURF, linewidth=1.2, zorder=5)
def mean_bar(ax, x, v, hw=.3): ax.hlines(v, x - hw, x + hw, color=INK, linewidth=2.4, zorder=6)
LOGT = lambda a, t: (a.set_yscale('log'), a.set_yticks(t), a.set_yticklabels([str(x) for x in t]), a.minorticks_off())
XL = lambda m: NAME[m]

# ---- fig01 headline decomposition ----------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw=dict(width_ratios=[1.05, 1]))
F8 = {m: per_seed(m, lambda e: F(sel(e, .5, 0))[:, 7].mean()) for m in M}
a = ax[0]
for i, m in enumerate(M):
    f = F8[m].mean(); a.bar(i, A8, color=AGREY, width=.62, zorder=3); a.bar(i, f, bottom=A8, color=COL[m], width=.62, zorder=3)
    a.text(i, A8 / 2, f'A = {A8:.1f}', ha='center', va='center', color='white', fontsize=10.5, fontweight=600)
    a.text(i, A8 + f + .7, f'F = {f:.1f}', ha='center', fontsize=10.5, color=INK, fontweight=600)
a.set_xticks(range(6)); a.set_xticklabels([XL(m) for m in M]); a.set_ylim(0, 44); a.grid(axis='x', visible=False)
a.set_ylabel('error at h = 8 (sum of squared error)'); a.set_title('Total error = A (ambiguity, same for all) + F (memory failure)')
b = ax[1]
for i, m in enumerate(M):
    v = F8[m]; dots(b, i, v, COL[m]); mean_bar(b, i, v.mean()); b.text(i, v.max() * 1.25, f'{v.mean():.1f}', ha='center', fontsize=10.5, color=INK, fontweight=600)
b.axhline(A8, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2); b.text(5.45, A8 * 1.07, 'A', ha='right', color=INK2, fontsize=10.5, fontweight=600)
LOGT(b, [2, 5, 10, 20]); b.set_ylim(1.2, 40); b.set_xticks(range(6)); b.set_xticklabels([XL(m) for m in M]); b.grid(axis='x', visible=False)
b.set_ylabel('F at h = 8 (log scale)'); b.set_title('Only the windowed transformers fail; their F is as large as A')
note(fig, 'Test grid, p = 0.5, no cue, prediction made at the last frame before the ball reappears. Left: 3-seed means. Right: dots are single seeds, black bar is the mean.')
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'fig01_headline_decomposition')

# ---- fig02 error by horizon ----------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True); h = np.arange(1, 9)
for a, p, t in ((ax[0], .5, 'Ambiguous world (p = 0.5), no cue'), (ax[1], 0., 'Control world (p = 0), no cue: A = 0')):
    if p:
        Am = A(sel(EV['gru'][0], p, 0)).mean(0); a.plot(h[1:], Am[1:], color=INK, linestyle=(0, (4, 3)), linewidth=2.2, zorder=6)
    end = {}
    for m in M:
        cur = np.array([F(sel(e, p, 0)).mean(0) for e in EV[m]])
        for r in cur: a.plot(h, r, color=COL[m], linewidth=1, alpha=.35)
        a.plot(h, cur.mean(0), color=COL[m], linewidth=2.4, marker='o', markersize=4.5, zorder=5); end[m] = cur.mean(0)[-1]
    if p: end['A'] = Am[-1]
    for m, y in spread(end, .085).items():
        if m == 'A': a.text(8.15, y, 'A', fontsize=12.5, fontweight=700, va='center')
        else: a.text(8.15, y, NAME[m], color=COL[m], fontsize=10.5, fontweight=600, va='center')
    LOGT(a, [.5, 1, 2, 5, 10, 20, 50]); a.set_ylim(.35, 80); a.set_xlim(.8, 9.4); a.set_xticks(h); a.set_xlabel('horizon h (frames ahead)'); a.set_title(t)
ax[0].set_ylabel('F (log scale); A dashed')
note(fig, 'Thick line: 3-seed mean. Thin lines: single seeds. A at h = 1 is 0.02 (below the axis). Prediction at the last frame before the ball reappears.')
fig.tight_layout(rect=(0, .04, 1, 1)); save(fig, 'fig02_error_by_horizon')

# ---- fig03 F vs hiding time ----------------------------------------------------------------------------------------------------------------
edges = list(range(2, 38, 4)); mid = np.array([(a + b - 1) / 2 for a, b in zip(edges[:-1], edges[1:])])
fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.8), sharey=True)
for a, p, t in ((ax[0], 0., 'Control world (p = 0), no cue'), (ax[1], .5, 'Ambiguous world (p = 0.5), no cue')):
    for m in M:
        cur = np.array([[F(sel(e, p, 0, (lo, hi)))[:, 7].mean() if len(sel(e, p, 0, (lo, hi))) > 8 else np.nan for lo, hi in zip(edges[:-1], edges[1:])] for e in EV[m]])
        for r in cur: a.plot(mid, r, color=COL[m], linewidth=1, alpha=.35)
        a.plot(mid, np.nanmean(cur, 0), color=COL[m], linewidth=2.4, marker='o', markersize=4.5, zorder=5)
    for w, nm in ((8, 'TF-8 window'), (16, 'TF-16 window')):
        a.axvline(w, color=MUTE, linestyle=(0, (2, 3)), linewidth=1.2); a.text(w + .4, 120, nm, fontsize=9.5, color=INK2, va='top')
    if p:
        Av = np.array([A(sel(EV['gru'][0], p, 0, (lo, hi)))[:, 7].mean() if len(sel(EV['gru'][0], p, 0, (lo, hi))) > 8 else np.nan for lo, hi in zip(edges[:-1], edges[1:])])
        a.plot(mid, Av, color=INK, linestyle=(0, (4, 3)), linewidth=2, zorder=6); a.text(mid[0] - 1.2, Av[0] * 1.12, 'A', fontsize=12.5, fontweight=700)
    LOGT(a, [1, 2, 5, 10, 20, 50, 100]); a.set_ylim(1, 130); a.set_xlim(2, 36); a.set_xlabel('hiding time T (frames the ball stays behind the wall)'); a.set_title(t)
ax[0].set_ylabel('F at h = 8 (log scale)')
fig.legend(handles=[plt.Line2D([], [], color=COL[m], linewidth=2.6, marker='o', markersize=5, label=XL(m)) for m in M], ncol=6, loc='lower center', bbox_to_anchor=(.5, .045), fontsize=10.5, handlelength=1.6, columnspacing=2.2)
note(fig, 'Each windowed model fails once the ball is hidden for longer than its context: a memory failure, not ambiguity. 3-seed mean (thick), single seeds (thin).')
fig.tight_layout(rect=(0, .1, 1, 1)); save(fig, 'fig03_F_vs_hiding_time')

# ---- fig04 cue use -------------------------------------------------------------------------------------------------------------------------------
ells = [2, 4, 8, 12, 16, 24, 32, 48]; xs = np.arange(len(ells) + 1)
fig, a = plt.subplots(figsize=(12.2, 5.6))
end = {}
for m in M:
    cur = np.array([[F(sel(e, .5, l)).mean() for l in [0] + ells] for e in EV[m]])
    for r in cur: a.plot(xs, r, color=COL[m], linewidth=1, alpha=.35)
    a.plot(xs, cur.mean(0), color=COL[m], linewidth=2.4, marker='o', markersize=4.5, zorder=5); end[m] = cur.mean(0)[-1]
for m, y in spread(end, .075).items(): a.text(xs[-1] + .15, y, XL(m), color=COL[m], fontsize=10.5, fontweight=600, va='center')
a.scatter([0], [A(sel(EV['gru'][0], .5, 0)).mean()], marker='D', s=70, facecolor=SURF, edgecolor=INK, linewidth=1.8, zorder=7)
a.text(-.25, 31, 'Diamond: A = 9.2 with no cue\nA = 0 in every cued condition', fontsize=10.5, fontweight=600, va='top', linespacing=1.4)
LOGT(a, [.7, 1, 2, 5, 10, 20]); a.set_ylim(.6, 34); a.set_xticks(xs); a.set_xticklabels(['no cue'] + [str(l) for l in ells]); a.set_xlim(-.3, xs[-1] + 1.3)
a.set_xlabel('cue lag (frames between the cue light and the reappearance)'); a.set_ylabel('F, mean over h = 1..8 (log scale)')
a.set_title('Models that remember use a cue shown 48 frames earlier; the slot model ignores it')
note(fig, 'p = 0.5. A cue removes the ambiguity, so any remaining error is failure. 3-seed mean (thick), single seeds (thin).')
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'fig04_cue_use')

# ---- fig05 seed spread -----------------------------------------------------------------------------------------------------------------------
cued = [2, 4, 8, 12, 16, 24, 32, 48]
conds = [('No cue, p = 0.5', lambda e: F(sel(e, .5, 0))[:, 7].mean(), (1, 90)), ('No cue, p = 0 (control)', lambda e: F(sel(e, 0., 0))[:, 7].mean(), (1, 90)),
         ('Cue shown, p = 0.5 (mean over lags)', lambda e: np.mean([F(sel(e, .5, l)).mean() for l in cued]), (.8, 40))]
fig, ax = plt.subplots(1, 3, figsize=(14.4, 5.2))
for a, (t, fn, yl) in zip(ax, conds):
    for i, m in enumerate(M):
        v = per_seed(m, fn); dots(a, i, v, COL[m], w=.2, s=46); mean_bar(a, i, v.mean(), .34)
        a.text(i, v.max() * 1.2, f'{v.mean():.1f}', ha='center', fontsize=10, color=INK, fontweight=600)
    LOGT(a, [1, 2, 5, 10, 20, 50]); a.set_ylim(*yl); a.grid(axis='x', visible=False)
    a.set_xticks(range(6)); a.set_xticklabels([XL(m) for m in M], fontsize=9.5); a.set_title(t, fontsize=12.5)
ax[0].set_ylabel('F at h = 8 (log scale)'); ax[2].set_ylabel('F, mean over h (log scale)')
fig.suptitle('Seed spread: GRU is stable, TF-full, SSM and Slot move a lot between seeds', x=.012, ha='left', fontsize=15, fontweight=600, y=.98)
note(fig, 'Dots: seeds 0, 1, 2. Black bar: mean. Seed 0 was the best seed for TF-full and Slot, so a single seed cannot rank GRU, SSM, TF-full and Slot.')
fig.tight_layout(rect=(0, .05, 1, .93)); save(fig, 'fig05_seed_spread')

# ---- fig06 extra F under ambiguity ---------------------------------------------------------------------------------------------------------
fig, a = plt.subplots(figsize=(8.8, 5.2)); keep = ['gru', 'tfull', 'ssm', 'slot']
for i, m in enumerate(keep):
    v = per_seed(m, lambda e: F(sel(e, .5, 0))[:, 7].mean() - F(sel(e, 0., 0))[:, 7].mean())
    dots(a, i, v, COL[m], w=.17, s=50); mean_bar(a, i, v.mean()); a.text(i + .36, v.mean(), f'{v.mean():+.2f}', fontsize=10.5, fontweight=600, va='center')
a.axhline(0, color=INK2, linewidth=1.2); a.set_xticks(range(4)); a.set_xticklabels([XL(m) for m in keep]); a.grid(axis='x', visible=False)
a.set_xlim(-.6, 3.9); a.set_ylabel('F(p = 0.5) minus F(p = 0), at h = 8'); a.set_title('Ambiguity adds little extra memory failure on average')
note(fig, 'Same models and hiding times; only the dial differs. Dots: seeds, black bar: mean (the SSM mean is lifted by seed 1).\nWindowed transformers omitted: their F is set by the window.')
fig.tight_layout(rect=(0, .08, 1, 1)); save(fig, 'fig06_extra_F_under_ambiguity')
