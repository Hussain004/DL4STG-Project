"""python3 scripts/plot/figs_extra.py (from the repo root) -> fig10 cue probe, fig11 training curves, fig12 summary table"""
import sys, re; sys.path.insert(0, 'scripts/plot')
from style import *
from matplotlib.patches import Rectangle
LOGT = lambda a, t: (a.set_yscale('log'), a.set_yticks(t), a.set_yticklabels([str(x) for x in t]), a.minorticks_off())
XL = lambda m: NAME[m]

# ---- fig10: can the cue colour be read back from the state? ------------------------------------------------------------------------------
lags = [2, 8, 16, 32]; xs = np.arange(4)
P = {'GRU (mean of 3 seeds, every seed 100%)': ([1.00, 1.00, 1.00, 1.00], COL['gru'], 3), 'Slot (mean of 3 seeds)': ([.97, .55, .50, .47], COL['slot'], 3),
     'Slot seed 0': ([.96, .54, .50, .47], COL['slot'], 1.2), 'Slot seed 1': ([1.00, .60, .49, .47], COL['slot'], 1.2), 'Slot seed 2': ([.94, .52, .50, .47], COL['slot'], 1.2)}
fig, a = plt.subplots(figsize=(9.6, 5.4))
a.axhline(.5, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2); a.text(-.12, .515, 'chance (50%)', va='bottom', fontsize=10, color=INK2, fontweight=600)
for k, (v, c, lw) in P.items():
    a.plot(xs, v, color=c, linewidth=lw, marker='o' if lw > 2 else None, markersize=6, alpha=1 if lw > 2 else .45, zorder=5 if lw > 2 else 3)
a.text(3.08, 1.0, 'GRU', color=COL['gru'], fontsize=11, fontweight=600, va='center'); a.text(3.08, .47, 'Slot', color=COL['slot'], fontsize=11, fontweight=600, va='center')
a.set_xticks(xs); a.set_xticklabels([str(l) for l in lags]); a.set_xlim(-.2, 3.6); a.set_ylim(.4, 1.04); a.set_yticks([.5, .6, .7, .8, .9, 1.0]); a.set_yticklabels(['50%', '60%', '70%', '80%', '90%', '100%'])
a.set_xlabel('cue lag (frames between the cue light and the last hidden frame)'); a.set_ylabel('cue colour decoded from the state (test accuracy)')
a.set_title('The slot model keeps the cue for about 2 frames; the GRU keeps it')
note(fig, 'Logistic probe on the state at the last hidden frame, p = 0.5, n = 1439 / 1439 / 1399 / 750 clips per lag, state of the whole model. Thin yellow lines: single seeds.\nIn every seed each part of the slot state (predicted slots, GRU hidden state, attended slots) is at chance from lag 8 or 16.\nThe SSM read 100% in an earlier, smaller probe (n about 700), not shown.', y=.01)
fig.tight_layout(rect=(0, .14, 1, 1)); save(fig, 'fig10_cue_probe')

# ---- fig11: training curves -------------------------------------------------------------------------------------------------------------------
def curve(f):
    d = {}
    for ln in open(f):
        m = re.match(r'\S+ step (\d+) loss ([\d.]+)', ln)
        if m: d[int(m[1])] = float(m[2])
    k = sorted(d); return np.array(k), np.array([d[i] for i in k])
fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
a = ax[0]
for m in ['gru', 'tfull', 'ssm', 't16', 't8']:
    cs = [curve(f'logs3/{m}c_s{s}.log') for s in range(3)]
    for st, ls in cs: a.plot(st, ls, color=COL[m], linewidth=1, alpha=.4)
    n = min(len(c[0]) for c in cs); a.plot(cs[0][0][:n], np.mean([c[1][:n] for c in cs], 0), color=COL[m], linewidth=2.4)
    a.text(24300, np.mean([c[1][-1] for c in cs]) * {'gru': 1.08, 'ssm': .93, 't8': 1.06, 't16': .96}.get(m, 1), NAME[m], color=COL[m], fontsize=10.5, fontweight=600, va='center')
a.set_yscale('log'); a.set_xlim(0, 27500); a.set_ylim(1.5e-3, 6e-2); a.set_xlabel('training step'); a.set_ylabel('training loss (weighted MSE, log scale)'); a.set_title('GRU and SSM sit on a plateau, then drop; window transformers end higher')
a.set_yticks([2e-3, 5e-3, 1e-2, 2e-2, 5e-2]); a.set_yticklabels(['0.002', '0.005', '0.01', '0.02', '0.05']); a.minorticks_off()
b = ax[1]; cs = [curve(f'logs3/slotc_s{s}.log') for s in range(3)]
for st, ls in cs: b.plot(st, ls, color=COL['slot'], linewidth=1, alpha=.4)
st = cs[0][0]; ls = np.mean([c[1] for c in cs], 0); b.plot(st, ls, color=COL['slot'], linewidth=2.4)
b.set_yscale('log'); b.set_xlabel('training step'); b.set_ylabel('training loss (log scale)'); b.set_title('Slot model: a long plateau, then it escapes')
i8 = int(np.argmin(abs(st - 8000))); b.annotate('plateau, then a fall: loss is below 0.03\nfrom step 9,800 / 13,800 / 15,600 (seeds 0 / 1 / 2)', (st[i8], ls[i8]), (14500, .12), fontsize=10.5, color=INK2, arrowprops=dict(arrowstyle='-', color=MUTE), va='center')
b.set_yticks([.005, .01, .02, .05, .1, .2]); b.set_yticklabels(['0.005', '0.01', '0.02', '0.05', '0.1', '0.2']); b.minorticks_off()
note(fig, 'Mean of 3 seeds (thick) and single seeds (thin), in both panels. The slot loss includes a reconstruction term and a different step stride, so it is not comparable with the left panel.')
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'fig11_training_curves')

# ---- fig12: summary table ----------------------------------------------------------------------------------------------------------------------
cued = [2, 4, 8, 12, 16, 24, 32, 48]
cols = [('F at h = 8\np = 0.5, no cue', lambda e: F(sel(e, .5, 0))[:, 7].mean()), ('F at h = 8\np = 0, control', lambda e: F(sel(e, 0., 0))[:, 7].mean()),
        ('F(p = 0.5) minus\nF(p = 0)', lambda e: F(sel(e, .5, 0))[:, 7].mean() - F(sel(e, 0., 0))[:, 7].mean()), ('F, cue shown\nmean over h and lags', lambda e: np.mean([F(sel(e, .5, l)).mean() for l in cued]))]
fig, a = plt.subplots(figsize=(12.6, 4.9)); a.axis('off'); a.grid(False)
x0 = [.02, .27, .46, .65, .84]; y0 = .92
a.text(x0[0], y0, 'Model', fontsize=12, fontweight=600, transform=a.transAxes, va='top')
for x, (h, _) in zip(x0[1:], cols): a.text(x, y0, h, fontsize=12, fontweight=600, transform=a.transAxes, va='top', linespacing=1.3)
for i, m in enumerate(M):
    y = .70 - i * .125
    if i % 2 == 0: a.add_patch(Rectangle((0, y - .055), 1, .115, transform=a.transAxes, color='#f1f0ec', zorder=0))
    a.add_patch(Rectangle((x0[0], y - .012), .014, .05, transform=a.transAxes, color=COL[m]))
    a.text(x0[0] + .026, y + .012, XL(m) + (f'  (n = {len(EV[m])})' if len(EV[m]) < 3 else ''), fontsize=12, fontweight=600, transform=a.transAxes, va='center')
    for x, (_, fn) in zip(x0[1:], cols):
        v = np.array([fn(e) for e in EV[m]]); s = f'{v.mean():.2f}' if len(v) > 1 else f'{v.mean():.2f}'
        if len(v) > 1: s += f'  ± {v.std(ddof=1):.2f}'
        a.text(x, y + .012, s, fontsize=12, transform=a.transAxes, va='center')
note(fig, f'A at h = 8 is {A8:.1f} for p = 0.5 and 0 for p = 0 and for every cued condition. Mean ± sd over 3 seeds. F is in summed squared error, cue cell excluded.\nNegative values for TF-16 and TF-8 are not gains: their window failure is worse at p = 0.', y=.01)
fig.suptitle('Memory failure F by model', x=.012, ha='left', fontsize=15, fontweight=600, y=.97)
fig.tight_layout(rect=(0, .08, 1, .93)); save(fig, 'fig12_summary_table')

# ---- fig19: what the slot state does with the cue light ----------------------------------------------------------------------------------------------
T = {(k, sd): np.load(f'results3/diagnostics/slot_cue_trace_{k}_s{sd}.npz') for k in ('gru', 'ssm', 'slot') for sd in range(3)}
fig, ax = plt.subplots(1, 3, figsize=(15.6, 5.4), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1])); j = np.arange(32)
for a, key, ttl, yl in ((ax[0], 'out', 'Flip the cue colour: does the forecast move?', 'forecast change (1 = ball jumps sides)'), (ax[1], 'div', 'Flip the cue colour: how much does the state change?', 'relative state change (log scale)')):
    end = {}
    for k in ('gru', 'ssm', 'slot'):
        cur = np.array([T[(k, sd)][key] for sd in range(3)])
        if key == 'div': cur = np.clip(cur, 1e-4, None)
        for r in cur: a.plot(j, r, color=COL[k], linewidth=1, alpha=.35)
        a.plot(j, cur.mean(0), color=COL[k], linewidth=2.4); end[k] = cur.mean(0)[-1]
    for k, y in (spread(end, .22) if key == 'div' else spread({m: max(v, .03) for m, v in end.items()}, .07)).items(): a.text(31.8, y, NAME[k], color=COL[k], fontsize=10.5, fontweight=600, va='center')
    a.set_xlim(-.5, 36); a.set_xlabel('frames since the cue light'); a.set_ylabel(yl, fontsize=10); a.set_title(ttl, fontsize=12.5)
ax[0].axvspan(-.5, 23.5, color=GRID, alpha=.55, zorder=0); ax[0].text(12, .52, 'an 8-frame forecast cannot\nreach the reappearance yet', ha='center', fontsize=9.5, color=INK2, linespacing=1.4); ax[0].set_ylim(-.03, 1.05)
ax[1].set_yscale('log'); ax[1].set_ylim(8e-5, 2); ax[1].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); ax[1].set_yticklabels(['0.01%', '0.1%', '1%', '10%', '100%']); ax[1].minorticks_off()
b = ax[2]; sh = ['#f7dc9b', '#eda100', '#b57a00', '#6e4a00']; lab = []
for sd in range(3):
    for t, key in enumerate(('share', 'share0')):
        x = sd * 2.6 + t * .9; v = T[('slot', sd)][key]; v = v / v.sum(); bot = 0
        for q in range(4): b.bar(x, v[q], bottom=bot, width=.8, color=sh[q], edgecolor=SURF, linewidth=1, zorder=3); bot += v[q]
        lab.append((x, 'cue frame' if t == 0 else 'frame before'))
b.set_xticks([l[0] for l in lab]); b.set_xticklabels([l[1].replace(' ', '\n') for l in lab], fontsize=8.8); b.set_ylim(0, 1.03); b.set_yticks([0, .25, .5, .75, 1]); b.set_yticklabels(['0', '25%', '50%', '75%', '100%']); b.grid(axis='x', visible=False)
for sd in range(3): b.text(sd * 2.6 + .45, 1.045, f'seed {sd}', ha='center', fontsize=10.5, fontweight=600)
b.set_ylabel('share of the cue-light tokens'); b.set_title('Which slot takes the cue light?', fontsize=12.5, pad=24)
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=sh[q], label=f'slot {q}') for q in range(4)], loc='lower right', bbox_to_anchor=(.985, .075), ncol=4, fontsize=9.5, handlelength=1.2, columnspacing=1.4, title='right panel: slot', title_fontsize=9)
note(fig, 'Cued test clips, p = 0.5, cue 32 frames before the reappearance, 76 clips per model and seed.\nLeft and middle: thin lines are single seeds, thick lines the mean. Right: no slot takes the light. The split of its tokens is the same\nwith and without the cue (in seed 1, slot 1 holds that corner either way).', y=.012)
fig.tight_layout(rect=(0, .14, 1, 1)); save(fig, 'fig19_slot_cue_trace')
