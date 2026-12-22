"""python3 scripts/plot/figs_drive.py [TAU] (from the repo root) -> presentation/figs/fig13..fig18 (driving application). Needs results3/drive/*.npz (evaluate_drive.py). fig13 is a drawing and needs no data."""
import sys; sys.path.insert(0, 'scripts/plot'); sys.path.insert(0, 'scripts/main')
from style import *
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, FancyArrowPatch
TAU = float(sys.argv[1]) if len(sys.argv) > 1 else .25
BALLC, WALLC, ROADC, WALKC, CARC = '#ff4040', '#8c8c94', '#e4e3df', '#f1f0ec', '#3b3a38'

# ---- fig13: the toy world as a street -------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.2, 5.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 44.7); ax.axis('off'); ax.grid(False)
ax.add_patch(Rectangle((1, 5), 56, 34, color=ROADC, zorder=0)); ax.add_patch(Rectangle((1, 17.5), 56, 9, color=WALKC, zorder=1))
ax.text(2, 40.4, 'Street seen from above', fontsize=13, fontweight=600); ax.text(2, 6, 'road and pavement', fontsize=9.5, color=MUTE)
ax.add_patch(Rectangle((23, 8), 10, 28, color=WALLC, zorder=3)); ax.text(28, 36.9, 'parked van', ha='center', fontsize=11, fontweight=600); ax.text(28, 6.3, '(the wall)', ha='center', fontsize=9.5, color=INK2)
for k in range(7): ax.add_patch(Rectangle((37, 6 + k * 4.4), 10, 2.5, color='white', zorder=2))
ax.add_patch(Rectangle((37, 6), 10, 30, fill=False, edgecolor=INK2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)); ax.text(42, 36.9, 'crossing', ha='center', fontsize=11, fontweight=600); ax.text(42, 34.2, '(far side of the van)', ha='center', fontsize=9.5, color=INK2)
ax.add_patch(Circle((11, 22), 1.7, color=BALLC, zorder=5)); ax.text(11, 25.2, 'pedestrian', ha='center', fontsize=11, fontweight=600); ax.text(11, 18.6, '(the ball)', ha='center', fontsize=9.5, color=INK2)
ar = lambda p, q, **k: ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=14, linewidth=2.2, zorder=6, **k))
ar((13.4, 22), (22.4, 22), color=INK2); ar((33.6, 22), (45, 22), color=BALLC); ar((22.4, 15.4), (13.4, 15.4), color=BALLC, linestyle=(0, (3, 2)))
ax.text(39.3, 22.5, 'goes on', fontsize=10.5, color='#c92a2a', fontweight=600, ha='center', va='bottom', zorder=8, bbox=dict(boxstyle='round,pad=0.2', fc=SURF, ec='none')); ax.text(39.3, 20.9, 'probability 1 - p', fontsize=9.5, color='#c92a2a', ha='center', va='top', zorder=8, bbox=dict(boxstyle='round,pad=0.2', fc=SURF, ec='none'))
ax.text(17.9, 14.2, 'turns back', fontsize=10.5, color='#c92a2a', fontweight=600, ha='center', va='top'); ax.text(17.9, 12.4, 'probability p', fontsize=9.5, color='#c92a2a', ha='center', va='top')
ax.add_patch(FancyBboxPatch((39.6, 0.9), 4.8, 3.2, boxstyle='round,pad=0.2,rounding_size=1', color=CARC, zorder=6)); ax.add_patch(Rectangle((40.3, 2.7), 3.4, .8, color='white', zorder=7))
ar((42, 4.6), (42, 8.4), color=CARC); ax.text(46.2, 3.2, 'ego car', fontsize=11, fontweight=600, va='center'); ax.text(46.2, 1.0, 'yield or go?', fontsize=9.5, color=INK2, va='center')
x0 = 62
ax.text(x0, 40.4, 'The planner', fontsize=13, fontweight=600)
ax.text(x0, 36.1, 'At the last frame before the pedestrian can be seen again,\nthe planner reads the 8 forecast frames. It yields if the ball\nmass on the crossing is at least 0.25 of a ball.', fontsize=10.5, color=INK2, va='top', linespacing=1.5)
rows = [('#2a9d5c', 'Yields, pedestrian crosses', 'correct'), ('#d6453a', 'Does not yield, pedestrian crosses', 'collision'), ('#eda100', 'Yields, pedestrian turned back', 'unnecessary stop'), ('#2a9d5c', 'Does not yield, pedestrian turned back', 'correct')]
for i, (c, a, b) in enumerate(rows):
    y = 27.3 - i * 3.2; ax.add_patch(Rectangle((x0, y - .9), 1.3, 1.8, color=c)); ax.text(x0 + 2.2, y, a, fontsize=10.5, va='center'); ax.text(98, y, b, fontsize=10.5, va='center', ha='right', fontweight=600)
ax.plot([x0, 98], [13.3, 13.3], color=GRID, linewidth=1.2)
ax.text(x0, 11.6, 'Where the errors come from', fontsize=11.5, fontweight=600, va='top')
ax.text(x0, 8.4, 'Oracle planner: the same rule on the exact forecast. Its\nerrors are forced by ambiguity (A). No model can avoid them.', fontsize=10.5, color=INK2, va='top', linespacing=1.5)
ax.text(x0, 3.2, 'Extra errors that only the model makes are memory\nfailure (F).', fontsize=10.5, color=INK2, va='top', linespacing=1.5)
note(fig, 'The same toy world as before: wall = van, ball = pedestrian. At the wall centre the pedestrian goes on with probability 1 - p or turns back with probability p. A one-frame cue light can show which.', y=.012)
fig.tight_layout(rect=(0, .04, 1, 1)); save(fig, 'fig13_driving_setup')

# ---- data figures ---------------------------------------------------------------------------------------------------------------------------------
import analyze_drive as ad
MA = [m for m in M if ad.load(m)]                                              # models with driving results
DR = {m: [ad.rows(e) for e in ad.load(m)] for m in MA}
sc_of = lambda g, k: g[ad.SCEN[k][1](g)]
XL = lambda m: NAME[m]
pct = lambda v: np.percentile(v, [5, 25, 50, 75, 95])

# ---- fig14: what the planner sees (score by outcome) -----------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(14.6, 5.4), sharey=True)
for a, k in zip(ax, ('p50', 'cue', 'p0')):
    groups = [('oracle', None)] + [(XL(m), m) for m in MA]
    for i, (nm, m) in enumerate(groups):
        pool = np.concatenate([sc_of(g, k) for g in DR[m or MA[0]]]); src = 0 if m is None else 2; col = AGREY if m is None else COL[m]
        for j, (go, dx) in enumerate(((1, -.17), (0, .17))):
            v = ad.score(pool[pool[:, 6] == go], src)
            if len(v) == 0: continue
            q = pct(v); x = i + dx
            a.vlines(x, q[0], q[4], color=col, linewidth=1.6, zorder=3); a.add_patch(Rectangle((x - .13, q[1]), .26, q[3] - q[1], facecolor=col if go else SURF, edgecolor=col, linewidth=1.8, zorder=4)); a.hlines(q[2], x - .13, x + .13, color=INK if go else col, linewidth=2.2, zorder=5)
    a.axhline(TAU, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2); a.set_xticks(range(len(groups))); a.set_xticklabels([g[0] for g in groups], fontsize=9.5); a.set_xlim(-.6, len(groups) - .4); a.grid(axis='x', visible=False)
    a.set_title(ad.SCEN[k][0] + ('  (A = 0)' if k != 'p50' else '  (A large)'), fontsize=12.5)
ax[0].set_ylabel('strongest ball mass on the crossing, h = 1 to 8 (balls)'); ax[0].text(len(MA) + .4, TAU - .03, f'yield threshold {TAU:g}', fontsize=9.5, color=INK2, fontweight=600, ha='right', va='top')
ax[0].text(-.5, 2.45, 'filled box: the pedestrian goes on\noutline: it turns back', ha='left', va='top', fontsize=10, color=INK2, linespacing=1.4)
note(fig, 'Boxes: 25 to 75 percent of events, whiskers 5 to 95 percent, pooled over seeds. The oracle (exact forecast) cannot tell the two outcomes apart without a cue: with p = 0.5 both boxes sit at 0.5.')
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'fig14_driving_forecast_score')

# ---- fig15: unnecessary stops, by condition and by cue lag -------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(15.2, 5.8), gridspec_kw=dict(width_ratios=[1.3, 1])); SK = ('p0', 'p25', 'p50', 'cue'); w = .118; a = ax[0]
for gi, k in enumerate(SK):
    xs = gi + (np.arange(len(MA) + 1) - len(MA) / 2) * w
    for b, m in enumerate([None] + MA):
        v = np.array([d['stopo' if m is None else 'stop'] for d in ad.tab(TAU, MA[0] if m is None else m, k)]) * 100
        a.bar(xs[b], v.mean(), width=w * .9, color=AGREY if m is None else COL[m], zorder=3)
        if m is not None: a.scatter(xs[b] + np.linspace(-.03, .03, len(v)) if len(v) > 1 else [xs[b]], v, s=9, color=INK, zorder=5, linewidth=0)
        a.text(xs[b], v.mean() + 1.2, f'{v.mean():.0f}', ha='center', fontsize=8.5, color=INK, fontweight=600)
a.set_xticks(range(len(SK))); a.set_xticklabels([ad.SCEN[k][0] for k in SK], fontsize=10.5); a.grid(axis='x', visible=False); a.set_ylim(0, 60)
a.set_ylabel('unnecessary stops (% of events)'); a.set_title('Stops: forced by ambiguity without a cue, memory failure with one')
b = ax[1]; lags = [2, 4, 8, 12, 16, 24, 32, 48]; xl = np.arange(len(lags))
def bylag(m):
    out = []
    for g in DR[m]:
        g = g[(g[:, 0] == .5)]; out.append([ad.decide(g[g[:, 1] == l], TAU)['stop'] * 100 for l in lags])
    return np.array(out)
for m in MA:
    cur = bylag(m)
    for r in cur: b.plot(xl, r, color=COL[m], linewidth=1, alpha=.3)
    b.plot(xl, cur.mean(0), color=COL[m], linewidth=2.4, marker='o', markersize=4.5, zorder=5)
b.plot(xl, [np.mean([ad.decide(g[(g[:, 0] == .5) & (g[:, 1] == l)], TAU)['stopo'] * 100 for g in DR[MA[0]]]) for l in lags], color=INK, linestyle=(0, (4, 3)), linewidth=2.2, zorder=6)
b.set_xticks(xl); b.set_xticklabels([str(l) for l in lags]); b.set_xlabel('cue lag (frames between the cue light and the reappearance)'); b.set_ylim(-2, 60); b.set_title('With a cue: how long each model keeps it')
b.text(len(lags) - .75, 1.8, 'oracle', fontsize=10, fontweight=600, ha='right', va='bottom')
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=AGREY, label='oracle')] + [plt.Rectangle((0, 0), 1, 1, color=COL[m], label=XL(m)) for m in MA], ncol=len(MA) + 1, loc='lower center', bbox_to_anchor=(.5, .05), fontsize=10.5, handlelength=1.4, columnspacing=2.2)
note(fig, f'Yield threshold {TAU:g}. Left: grey = the oracle planner on the exact forecast; dots = seeds. Collisions stay below 1 percent for every model in every condition at this threshold, so only stops are shown. Right: p = 0.5, thin lines = seeds.')
fig.tight_layout(rect=(0, .1, 1, 1)); save(fig, 'fig15_driving_errors')

# ---- fig16: collisions against unnecessary stops as the threshold moves -------------------------------------------------------------------------------
taus = np.concatenate([np.geomspace(.01, 1, 70), [1.01, 5.]])
def curve(m, k, src):
    cs, ss = [], []
    for g in DR[m]:
        s = sc_of(g, k); z = s[:, 6] == 1; sc = ad.score(s, src); y = sc[None, :] >= taus[:, None]
        cs.append(((~y) & z[None]).mean(1) * 100); ss.append((y & ~z[None]).mean(1) * 100)
    return np.mean(ss, 0), np.mean(cs, 0)
fig, ax = plt.subplots(1, 2, figsize=(12.6, 7.4))
for a, k in zip(ax, ('p50', 'cue')):
    xo, yo = curve(MA[0], k, 0); a.plot(xo, yo, color=INK, linestyle=(0, (4, 3)), linewidth=2.4, zorder=6)
    for m in MA:
        xm, ym = curve(m, k, 2); a.plot(xm, ym, color=COL[m], linewidth=2.2, zorder=4)
        i = int(np.argmin(abs(taus - TAU))); a.scatter([xm[i]], [ym[i]], s=60, color=COL[m], edgecolor=SURF, linewidth=1.4, zorder=7)
    i = int(np.argmin(abs(taus - TAU))); a.scatter([xo[i]], [yo[i]], s=70, marker='D', color=INK, edgecolor=SURF, linewidth=1.4, zorder=8)
    a.set_xlim(-2, 58); a.set_ylim(-2, 58); a.set_aspect('equal'); a.set_xlabel('unnecessary stops (% of events)'); a.set_title(ad.SCEN[k][0] + ('  (A = 0)' if k == 'cue' else '  (A large)'), fontsize=12.5)
ax[0].set_ylabel('collisions (% of events)')
ax[0].text(27, 52, 'every model sits on the oracle line:\nambiguity forces the trade', fontsize=10, color=INK2, ha='center', linespacing=1.4)
ax[1].text(27, 52, 'diagonal = no information (coin flip)', fontsize=10, color=INK2, ha='center'); ax[1].text(1.5, 6, 'oracle, GRU,\nTF-full, SSM', fontsize=10, color=INK2, ha='left', va='bottom', linespacing=1.3)
fig.legend(handles=[plt.Line2D([], [], color=INK, linestyle=(0, (4, 3)), linewidth=2.4, label='oracle')] + [plt.Line2D([], [], color=COL[m], linewidth=2.6, label=XL(m)) for m in MA], ncol=len(MA) + 1, loc='lower center', bbox_to_anchor=(.5, .066), fontsize=10.5, handlelength=1.8, columnspacing=2.2)
note(fig, f'Each curve moves the yield threshold from 0.01 (always yield, bottom right) to above 1 (never yield, top left). Dots: threshold {TAU:g}. Down and to the left is better.\nThe oracle curve is the floor that ambiguity sets; the gap to it is memory failure.')
fig.tight_layout(rect=(0, .15, 1, .97)); save(fig, 'fig16_driving_tradeoff')

# ---- fig17: driving errors against F ------------------------------------------------------------------------------------------------------------------
fig, a = plt.subplots(figsize=(9.6, 5.8)); mk = dict(p0='^', p25='v', p50='o', cue='s')
for m in MA:
    for k in SK:
        for d in ad.tab(TAU, m, k): a.scatter(d['F8'], (d['only'] - d['saved']) * 100, marker=mk[k], s=46, color=COL[m], edgecolor=SURF, linewidth=.8, alpha=.9, zorder=4)
a.axhline(0, color=INK2, linewidth=1.2); a.set_xscale('log'); a.set_xticks([1, 2, 5, 10, 20, 50]); a.set_xticklabels(['1', '2', '5', '10', '20', '50']); a.minorticks_off()
a.set_xlabel('F at h = 8, mean over the events of the condition (log scale)'); a.set_ylabel('extra driving errors against the oracle (percentage points)')
a.set_title('Large F costs driving errors only when the car could drive on')
hs = [plt.Line2D([], [], marker=mk[k], color=INK2, linestyle='', markersize=7, label=ad.SCEN[k][0]) for k in SK]
l1 = a.legend(handles=hs, loc='upper left', fontsize=9.5, title='condition (marker)', title_fontsize=9.5); a.add_artist(l1)
a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[m], label=XL(m)) for m in MA], loc='upper left', bbox_to_anchor=(0, .66), fontsize=9.5, title='model (colour)', title_fontsize=9.5)
for m, x, y, t in (('slot', 21.9, 51.8, 'Slot, cue shown'), ('t8', 36.8, 49.0, 'TF-8, cue shown'), ('t16', 28.1, 39.6, 'TF-16, cue shown')): a.text(x * 1.08, y, t, fontsize=9.5, color=INK2, va='center')
a.text(50, 4.2, 'TF-8 at p = 0: F = 52, no extra errors.\nA blurry forecast makes the car yield,\nwhich is right when the pedestrian goes on.', fontsize=9.5, color=INK2, ha='right', va='bottom', linespacing=1.4)
note(fig, 'One point per model, seed and condition. Extra errors = errors the model makes that the oracle does not,\nminus errors the oracle makes that the model happens to avoid. The three clusters at the top are the models that lose\na cue they could use. Yield threshold 0.25.')
fig.tight_layout(rect=(0, .11, 1, 1)); save(fig, 'fig17_driving_vs_F')

# ---- fig18: summary table -----------------------------------------------------------------------------------------------------------------------------------
cols = [('p = 0, no cue', 'p0', 'col'), ('p = 0.5, no cue', 'p50', 'col'), ('p = 0.5, no cue', 'p50', 'stop'), ('p = 0.5, cue shown', 'cue', 'col'), ('p = 0.5, cue shown', 'cue', 'stop')]
fig, a = plt.subplots(figsize=(13.2, 5.2)); a.axis('off'); a.grid(False); x0 = [.02, .24, .40, .56, .72, .88]; y0 = .92
a.text(x0[0], y0, 'Planner', fontsize=12, fontweight=600, transform=a.transAxes, va='top')
for x, (t, _, kind) in zip(x0[1:], cols): a.text(x, y0, f'{t}\n{"collisions" if kind == "col" else "unnecessary stops"} (%)', fontsize=11, fontweight=600, transform=a.transAxes, va='top', linespacing=1.3)
for i, m in enumerate([None] + MA):
    y = .70 - i * .105
    if i % 2 == 0: a.add_patch(Rectangle((0, y - .045), 1, .095, transform=a.transAxes, color='#f1f0ec', zorder=0))
    a.add_patch(Rectangle((x0[0], y - .012), .014, .05, transform=a.transAxes, color=AGREY if m is None else COL[m]))
    a.text(x0[0] + .026, y + .012, 'Oracle (exact forecast)' if m is None else XL(m), fontsize=12, fontweight=600, transform=a.transAxes, va='center')
    for x, (_, k, kind) in zip(x0[1:], cols):
        L = ad.tab(TAU, MA[0] if m is None else m, k); key = ('colo' if kind == 'col' else 'stopo') if m is None else kind; v = np.array([d[key] for d in L]) * 100
        s = f'{v.mean():.1f}' + (f'  ± {v.std(ddof=1):.1f}' if (m is not None and len(v) > 1) else ''); a.text(x, y + .012, s, fontsize=12, transform=a.transAxes, va='center')
fig.suptitle('Driving errors by planner', x=.012, ha='left', fontsize=15, fontweight=600, y=.97)
note(fig, f'Yield threshold {TAU:g}. Mean ± sd over 3 seeds. The oracle row is forced by ambiguity; a model above it fails to use what it saw. With p = 0 the pedestrian always goes on, so only collisions are possible.\nWith the cue shown there is no ambiguity, so the oracle makes no errors at all.', y=.01)
fig.tight_layout(rect=(0, .08, 1, .93)); save(fig, 'fig18_driving_summary_table')
