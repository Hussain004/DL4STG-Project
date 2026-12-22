"""python3 scripts/plot/figs_belief.py (from the repo root) -> fig20 belief metrics, fig21 position probe, fig22 side mass.
Data: results3/belief/*.npz (evaluate_belief.py) and logs3/slotcheck_diag.log (cue_diag4.py, seeds 0-2)."""
import sys, re; sys.path.insert(0, 'scripts/plot')
from style import *
B = {m: [np.load(f) for f in (f'results3/belief/{m}c_s{s}.npz' for s in range(3)) if os.path.exists(f)] for m in M}
CI = dict(tv=0, ph=1, ok=6, orc=7); TB = [(1, 8), (8, 16), (16, 24), (24, 32), (32, 64)]; TX = np.arange(len(TB)); TL = ['1-7', '8-15', '16-23', '24-31', '32+']
col = lambda e, k, h=K: e[:, 7 + CI[k] * K + h - 1]
def rows(e, p=None, cue=None, T=None):
    k = (e[:, 5] > 0) & (e[:, 4] >= 16)
    if p is not None: k &= e[:, 0] == p
    if cue == 'none': k &= e[:, 1] == 0
    elif cue == 'short': k &= (e[:, 1] > 0) & (e[:, 1] <= 16)
    elif cue == 'long': k &= e[:, 1] >= 24
    if T is not None: k &= (e[:, 3] >= T[0]) & (e[:, 3] < T[1])
    return e[k]
def win(a, y, y2=None):                                    # TF-8 / TF-16 window marks on a T-bin axis (bin 1 starts at T=8, bin 2 at T=16)
    for x, m, yy in ((.5, 't8', y), (1.5, 't16', y if y2 is None else y2)):
        a.axvline(x, color=COL[m], linestyle=(0, (3, 3)), linewidth=1.2, zorder=1); a.text(x + .05, yy, f'{NAME[m]} window', color=COL[m], fontsize=9, fontweight=600, va='top')
def lspread(ys, gap):                                      # end labels on a linear axis, pushed apart by at least gap, order kept
    out, prev = {}, None
    for k in sorted(ys, key=ys.get):
        y = ys[k] if prev is None or ys[k] - prev >= gap else prev + gap; out[k] = y; prev = y
    return out

# ---- fig20: where does the forecast put the hidden ball? ---------------------------------------------------------------------------------------------
CONDS = [('no cue\np = 0', 0., 'none'), ('no cue\np = 0.5', .5, 'none'), ('cue lag ≤ 16\np = 0.5', .5, 'short'), ('cue lag ≥ 24\np = 0.5', .5, 'long')]
fig, ax = plt.subplots(1, 3, figsize=(16.4, 5.6), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1])); w = .13
for a, k, ttl, yl in ((ax[0], 'tv', 'Belief error: how far the forecast is from the posterior', 'total variation at h = 8 (0 = exact, 1 = no overlap)'),
                      (ax[1], 'ph', 'Phantom mass: ball painted where it cannot be', 'forecast ball mass off the posterior, h = 8 (balls)')):
    for j, m in enumerate(M):
        v = np.array([[np.nanmean(col(rows(z['events'], p, cue), k)) for _, p, cue in CONDS] for z in B[m]])
        x = np.arange(4) + (j - 2.5) * w; a.bar(x, v.mean(0), width=w * .92, color=COL[m], zorder=3)
        if len(v) > 1: a.errorbar(x, v.mean(0), v.std(0, ddof=1), fmt='none', ecolor=INK2, elinewidth=1, capsize=0, zorder=4)
    a.set_xticks(range(4)); a.set_xticklabels([c[0] for c in CONDS], fontsize=10); a.set_ylabel(yl, fontsize=10); a.set_title(ttl, fontsize=12.5); a.grid(axis='x', visible=False)
ax[1].set_yscale('symlog', linthresh=.1); ax[1].set_ylim(0, 5); ax[1].set_yticks([0, .05, .1, .5, 1, 2, 4]); ax[1].set_yticklabels(['0', '0.05', '0.1', '0.5', '1', '2', '4']); ax[1].minorticks_off()
a = ax[2]; end = {}
for m in M:
    v = np.array([[np.nanmean(col(rows(z['events'], 0., None, t), 'ok')) for t in TB] for z in B[m]])
    a.plot(TX, v.mean(0), color=COL[m], linewidth=2.4, marker='o', markersize=5, zorder=4); end[m] = v.mean(0)[-1]
for m, y in lspread(end, .05).items(): a.text(TX[-1] + .12, y, NAME[m], color=COL[m], fontsize=10, fontweight=600, va='center')
win(a, 1.17, 1.1); a.set_xticks(TX); a.set_xticklabels(TL); a.set_xlim(-.3, 4.9); a.set_ylim(-.02, 1.2); a.set_yticks([0, .25, .5, .75, 1]); a.set_yticklabels(['0', '25%', '50%', '75%', '100%'])
a.set_xlabel('frames the ball was hidden (T)'); a.set_ylabel('ball found within 3 px at h = 8'); a.set_title('Reappearance success at p = 0 (no ambiguity)', fontsize=12.5)
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[m], label=NAME[m]) for m in M], ncol=6, loc='lower left', bbox_to_anchor=(.01, .085), fontsize=10.5, handlelength=1.2, columnspacing=1.8)
note(fig, 'Forecast made at the last hidden frame, horizon 8, valid test events with t1 ≥ 16. Mean of 3 seeds, bars show ± 1 seed sd. Ball map = per-pixel ball colour, pixels under 5% count as background.\n'
          'The exact forecast μ* scores 0 on both bar panels. At p = 0 it finds the ball in every event. With no cue at p = 0.5 nobody can "find" the ball, because μ* itself is two half balls.', y=.012)
fig.tight_layout(rect=(0, .15, 1, 1)); save(fig, 'fig20_belief_metrics')

# ---- fig21: is the ball still in the memory? linear probe of the entry position and velocity -------------------------------------------------------
def rmse(z, j, base=False):
    pb, T = z['probe'], z['probe_T']; t = ~np.isnan(pb[:, 0, 1]); y, yh, T = pb[t, j, 0], pb[t, j, 1], T[t]
    if base: yh = np.full_like(y, pb[~t, j, 0].mean())
    return np.array([np.sqrt(((y[b] - yh[b]) ** 2).mean()) for b in ((T >= a) & (T < c) for a, c in TB)])
fig, ax = plt.subplots(1, 2, figsize=(13.6, 5.6))
for a, j, ttl, yl in ((ax[0], 0, 'Where did the ball go behind the wall?', 'probe error, entry x (px)'), (ax[1], 2, 'How fast was it moving?', 'probe error, entry x velocity (px / frame)')):
    base = rmse(B['gru'][0], j, True); a.plot(TX, base, color=AGREY, linewidth=2, linestyle=(0, (4, 3)), zorder=3); end = {'base': base[-1]}
    for m in M:
        v = np.array([rmse(z, j) for z in B[m]]); a.plot(TX, v.mean(0), color=COL[m], linewidth=2.4, marker='o', markersize=5, zorder=4); end[m] = v.mean(0)[-1]
    for m, y in spread(end, .075).items(): a.text(TX[-1] + .12, y, 'no memory' if m == 'base' else NAME[m], color=AGREY if m == 'base' else COL[m], fontsize=10, fontweight=600, va='center')
    a.set_yscale('log'); a.set_xticks(TX); a.set_xticklabels(TL); a.set_xlim(-.3, 4.9); a.set_xlabel('frames the ball was hidden (T)'); a.set_ylabel(yl); a.set_title(ttl, fontsize=12.5); a.minorticks_off()
LOGT = lambda a, t: (a.set_yticks(t), a.set_yticklabels([f'{x:g}' for x in t]))
LOGT(ax[0], [.5, 1, 2, 5, 10, 20]); LOGT(ax[1], [.05, .1, .2, .5, 1, 2])
for a in ax:
    for x, m in ((.5, 't8'), (1.5, 't16')): a.axvline(x, color=COL[m], linestyle=(0, (3, 3)), linewidth=1.2, zorder=1)
note(fig, 'Ridge probe from the memory state at the last hidden frame to the ball position and velocity at the last frame before the wall. One fit over all T and p, ridge strength chosen on validation,\n'
          f'error on held-out test events (about {int(np.mean([(~np.isnan(z["probe"][:, 0, 1])).sum() for z in B["gru"]]))} per model and seed). Mean of 3 seeds, log scale.\nDashed grey: no memory (predict the train mean). Dotted verticals: the TF-8 and TF-16 window lengths. Entry y, y velocity and the hidden time give the same picture (results3/analysis_belief.txt).', y=.012)
fig.tight_layout(rect=(0, .1, 1, 1)); save(fig, 'fig21_position_probe')

# ---- fig22: side mass. On which side of the wall does the forecast put the ball? ---------------------------------------------------------------------
Q = {}
for ln in open('logs3/slotcheck_diag.log'):
    m = re.match(r's(\d) (\w+) (.*)', ln)
    if m: Q[(m[2], int(m[1]))] = [float(x) for x in re.findall(r'mean q ([\d.]+)', m[3])]
lags = [0, 2, 8, 32]; xs = np.arange(4)
fig, a = plt.subplots(figsize=(9.6, 5.6))
a.axhline(.5, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2); a.text(1.05, .485, 'even split: half a ball on each side', va='top', fontsize=10, color=INK2, fontweight=600)
end = {}
for m in ('gru', 'ssm', 'slot'):
    v = np.array([Q[(m, s)] for s in range(3) if (m, s) in Q])
    for r in v: a.plot(xs, r, color=COL[m], linewidth=1.1, alpha=.4, zorder=3)
    a.plot(xs, v.mean(0), color=COL[m], linewidth=2.6, marker='o', markersize=6, zorder=5); end[m] = v.mean(0)[-1]
for m, y in end.items(): a.text(3.1, y + (-.02 if m == 'slot' else 0), NAME[m], color=COL[m], fontsize=11, fontweight=600, va='center')
a.set_xticks(xs); a.set_xticklabels(['no cue'] + [str(l) for l in lags[1:]]); a.set_xlim(-.3, 3.6); a.set_ylim(.4, 1.02); a.set_yticks([.4, .5, .6, .7, .8, .9, 1]); a.set_yticklabels(['40%', '50%', '60%', '70%', '80%', '90%', '100%'])
a.set_xlabel('cue lag (frames between the cue light and the reappearance)'); a.set_ylabel('forecast ball mass on the true side (share)'); a.set_title('With a cue, GRU and SSM move the ball to the true side; Slot stays at 50/50')
note(fig, 'Forecast at h = 8 made at the last hidden frame, p = 0.5, test clips where the true ball is visible at h = 8 (n = 125 to 300 per lag), wall excluded.\nShare = ball mass on the true side divided by ball mass on both sides. Thin lines: single seeds, thick: mean of 3 seeds.', y=.012)
fig.tight_layout(rect=(0, .1, 1, 1)); save(fig, 'fig22_side_mass')

# ---- fig23: ablation. Slot with the cue cell kept in its reconstruction loss (slotu, seed 0) against Slot seed 0 and GRU ---------------------------------------
PRB = dict(slot=[.96, .54, .50, .47], gru=[1., 1., 1., 1.])                 # probe_cue2.py TEST accuracy, seed 0 (as in fig10)
PRB['slotu'] = [float(re.search(r'TEST ([\d.]+)', l)[1]) for l in open('logs3/slotu_check.log') if re.match(r's0 slotu ell=\s*\d+ all ', l)]
QU = [float(x) for l in open('logs3/slotu_check.log') if l.startswith('s0 slotu ell=0') for x in re.findall(r'mean q ([\d.]+)', l)]
LAG = [0, 2, 4, 8, 12, 16, 24, 32, 48]
Fl = lambda f: [F(sel(np.load(f)['events'], .5, l))[:, 7].mean() for l in LAG]
CU = dict(slot=(COL['slot'], 'Slot (cue cell masked, as trained)', '-'), slotu=(INK, 'Slot, cue cell unmasked', (0, (4, 2))), gru=(COL['gru'], 'GRU', '-'))
fig, ax = plt.subplots(1, 3, figsize=(16.4, 5.4))
a = ax[0]; a.axhline(.5, color=INK2, linestyle=(0, (4, 3)), linewidth=1.1); a.text(.05, .515, 'chance', fontsize=9.5, color=INK2, fontweight=600, va='bottom')
for k, v in PRB.items(): a.plot(range(4), v, color=CU[k][0], linestyle=CU[k][2], linewidth=2.4, marker='o', markersize=5)
a.set_xticks(range(4)); a.set_xticklabels(['2', '8', '16', '32']); a.set_ylim(.38, 1.04); a.set_yticks([.4, .5, .6, .7, .8, .9, 1]); a.set_yticklabels([f'{int(x * 100)}%' for x in [.4, .5, .6, .7, .8, .9, 1]])
a.set_xlabel('cue lag (frames)'); a.set_ylabel('cue colour decoded from the state'); a.set_title('Is the cue in the memory?', fontsize=12.5)
a = ax[1]
for k, f in (('slot', 'results3/slotc_s0.npz'), ('slotu', 'results3/slotuc_s0.npz'), ('gru', 'results3/gruc_s0.npz')): a.plot(range(9), Fl(f), color=CU[k][0], linestyle=CU[k][2], linewidth=2.4, marker='o', markersize=5)
a.set_xticks(range(9)); a.set_xticklabels(['no\ncue'] + [str(l) for l in LAG[1:]]); a.set_ylim(0, 26); a.set_xlabel('cue lag (frames)'); a.set_ylabel('F at h = 8'); a.set_title('Is the cue used? Failure error after a cue', fontsize=12.5)
a.text(2.2, 8.5, 'no cue: A = 9.2 for everyone,\nF is small for all three', fontsize=9.5, color=INK2, va='bottom', linespacing=1.35)
a = ax[2]; a.axhline(.5, color=INK2, linestyle=(0, (4, 3)), linewidth=1.1)
for k, v in (('slot', Q[('slot', 0)]), ('slotu', QU), ('gru', Q[('gru', 0)])): a.plot(range(4), v, color=CU[k][0], linestyle=CU[k][2], linewidth=2.4, marker='o', markersize=5)
a.set_xticks(range(4)); a.set_xticklabels(['no cue', '2', '8', '32']); a.set_ylim(.4, 1.02); a.set_yticks([.4, .5, .6, .7, .8, .9, 1]); a.set_yticklabels([f'{int(x * 100)}%' for x in [.4, .5, .6, .7, .8, .9, 1]])
a.set_xlabel('cue lag (frames)'); a.set_ylabel('forecast ball mass on the true side'); a.set_title('Which side does the forecast pick?', fontsize=12.5)
fig.legend(handles=[plt.Line2D([], [], color=c, linestyle=ls, linewidth=2.6, label=l) for c, l, ls in CU.values()], ncol=3, loc='lower left', bbox_to_anchor=(.01, .085), fontsize=10.5, handlelength=2.4, columnspacing=2.4)
note(fig, 'Seed 0 of each model, p = 0.5. The unmasked Slot is the same model, initialisation, data and steps as Slot seed 0; only the cue cell is no longer masked in its reconstruction loss.\n'
          'Left: logistic probe (as fig10). Middle: valid test events. Right: side mass at h = 8 (as fig22). It still does not use the cue, so the mask was not the reason.', y=.012)
fig.tight_layout(rect=(0, .15, 1, 1)); save(fig, 'fig23_slot_mask_ablation')
