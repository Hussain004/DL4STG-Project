"""python3 scripts/plot/figs_qual.py (from the repo root) -> fig07 forecasts at h=8 for 3 clips, fig08a/b forecast fan, fig09 anatomy of the world. Seed-0 models, single clips (illustrations)."""
import sys; sys.path.insert(0, 'scripts/plot')
from style import *
from matplotlib.patches import Circle, Rectangle
D = np.load('video_data_s0.npz'); KH = 8; BGc = np.array([20, 20, 31], np.uint8)
ORDER = ['gru', 'tfull', 'ssm', 't16', 't8', 'slot']
CL = {'A': 'Clip A\np = 0.5\nno cue', 'B': 'Clip B\np = 0.5\ncue 16 frames\nbefore', 'C': 'Clip C\np = 0\n(control)\nno cue'}
def meta(n): p, c, W, th, t1, T, cue, b0, nc, b1, b2 = D[n + '_meta']; return dict(p=p, c=c, W=W, th=int(th), t1=int(t1), T=int(T), cue=int(cue), b0=int(b0))
def im(a, mask=True):
    a = np.array(a).transpose(1, 2, 0).copy()
    if mask: a[:6, :6] = BGc
    return a
def cell(ax, a, border=INK2):
    ax.imshow(a, interpolation='nearest', extent=(0, 64, 64, 0)); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(border); s.set_linewidth(.8)
    ax.grid(False)

# ---- fig07: h = 8 forecast, three clips -----------------------------------------------------------------------------------------------------
cols = ['truth', 'mu'] + ORDER; heads = {'truth': 'What happens', 'mu': 'Optimal forecast'}
fig, ax = plt.subplots(3, 8, figsize=(15.2, 7.1))
for r, n in enumerate('ABC'):
    mt = meta(n); ts = mt['t1'] - 1
    for c, k in enumerate(cols):
        if k == 'truth': a, sub, col = im(D[n + '_X'][ts + KH], False), f'frame t*+8', INK
        elif k == 'mu': a, sub, col = im(D[n + '_MU'][ts, KH - 1]), f'A = {D[n + "_A"][ts, KH - 1]:.1f}', INK
        else: a, sub, col = im(D[n + f'_P_{k}'][ts, KH - 1]), f'F = {D[n + f"_F_{k}"][ts, KH - 1]:.1f}', COL[k]
        cell(ax[r, c], a); ax[r, c].set_xlabel(sub, fontsize=10.5, color=col if k not in ('truth', 'mu') else INK2, fontweight=600, labelpad=4)
        if r == 0: ax[r, c].set_title((heads.get(k) or NAME[k]), fontsize=11.5, color=col, fontweight=600, loc='center', pad=8)
    ax[r, 0].set_ylabel(CL[n], fontsize=10.5, color=INK, fontweight=600, rotation=0, ha='right', va='center', labelpad=10, linespacing=1.3)
fig.suptitle('The same 8-frame-ahead forecast, made at the last frame before the ball reappears', x=.012, ha='left', fontsize=15, fontweight=600, y=.985)
note(fig, 'Seed-0 models on three single test clips (illustrations, not averages). A: the ball turned back. B: it continued, cue light said so. C: it continued, no ambiguity. Cue cell not scored.')
fig.tight_layout(rect=(0, .04, 1, .94)); save(fig, 'fig07_forecasts_h8_three_clips')

# ---- fig08: forecast fan ----------------------------------------------------------------------------------------------------------------------
def fan(n, name, title):
    mt = meta(n); ts = mt['t1'] - 1; rows = ['truth', 'mu'] + ORDER
    fig, ax = plt.subplots(len(rows), KH, figsize=(12.6, 11.6))
    for r, k in enumerate(rows):
        for h in range(1, KH + 1):
            if k == 'truth': a = im(D[n + '_X'][ts + h], False)
            elif k == 'mu': a = im(D[n + '_MU'][ts, h - 1])
            else: a = im(D[n + f'_P_{k}'][ts, h - 1])
            cell(ax[r, h - 1], a)
            if k in ORDER: ax[r, h - 1].set_xlabel(f'{D[n + f"_F_{k}"][ts, h - 1]:.1f}', fontsize=9, color=COL[k], labelpad=2, fontweight=600)
            elif k == 'mu': ax[r, h - 1].set_xlabel(f'{D[n + "_A"][ts, h - 1]:.1f}', fontsize=9, color=INK2, labelpad=2, fontweight=600)
            if r == 0: ax[r, h - 1].set_title(f'h = {h}', fontsize=11, color=INK2, fontweight=600, pad=6)
        lbl = {'truth': 'What happens', 'mu': 'Optimal forecast\n(number: A)'}.get(k) or NAME[k] + '\n(number: F)'
        ax[r, 0].set_ylabel(lbl, fontsize=10.5, color=INK if k in ('truth', 'mu') else COL[k], fontweight=600, rotation=0, ha='right', va='center', labelpad=10)
    fig.suptitle(title, x=.012, ha='left', fontsize=15, fontweight=600, y=.99)
    note(fig, 'Forecasts of frames t*+1 .. t*+8, all made after frame t* = the last frame with no ball visible. Seed-0 models, single test clip.')
    fig.tight_layout(rect=(0, .03, 1, .965)); save(fig, name)
fan('A', 'fig08a_forecast_fan_ambiguous', 'Clip A (p = 0.5, no cue): the optimal forecast blends two balls, and models with memory match it')
fan('B', 'fig08b_forecast_fan_cued', 'Clip B (cue light shown): the optimal forecast is one sharp ball; the slot model still paints two')

# ---- fig09: anatomy of the world ------------------------------------------------------------------------------------------------------------
n = 'A'; mt = meta(n); X = D['A_X']; xh = D['A_xh']; y = D['A_y']; c, W = mt['c'], mt['W']; th, t1, T = mt['th'], mt['t1'], mt['T']
fig, ax = plt.subplots(1, 4, figsize=(15.6, 4.9))
frames = [th - 7, th + T // 2, t1 - 1, t1 + 5]
tt = ['1. The ball approaches the wall', '2. Behind the wall, nothing is visible', '3. At the last hidden frame, two futures remain', '4. The ball reappears on one side']
for k, (a, t) in enumerate(zip(ax, tt)):
    cell(a, im(X[frames[k]], False))
    a.set_title(t, fontsize=11.5, fontweight=600, pad=8)
    a.axvline(c, color='white', linestyle=(0, (2, 3)), linewidth=1, alpha=.8, ymin=.0, ymax=.91)
a0 = ax[0]; bx = xh[0][frames[0]]; by = y[frames[0]]
a0.annotate('ball', (bx, by), (bx - 13, by + 13), color='white', fontsize=10.5, fontweight=600, arrowprops=dict(arrowstyle='-', color='white', lw=1))
a0.text(c, 46, 'wall hides\neverything behind\nit, full height', color='#1b1b1f', fontsize=9.5, fontweight=600, ha='center', va='center', linespacing=1.3)
a0.annotate('p dial: bar length is p', (22, 2.5), (c, 13), color='#1b1b1f', fontsize=9.5, fontweight=600, ha='center', va='center', arrowprops=dict(arrowstyle='-', color='#1b1b1f', lw=1))
a0.text(8.3, 17, 'cue\nlight\nflashes\nhere', color='#ffd900', fontsize=8.5, fontweight=600, ha='center', va='center', linespacing=1.25)
a0.annotate('', (3, 6.3), (3, 11.5), arrowprops=dict(arrowstyle='->', color='#ffd900', lw=1.2))
a0.text(c, 61.5, 'centre line c', color='#1b1b1f', fontsize=8.5, ha='center', va='center')
ax[1].text(c, 32, f'hidden for\nT = {T} frames', color='#1b1b1f', fontsize=11, fontweight=600, ha='center', va='center')
for hyp, lbl, col in ((0, 'continues\nprob 1 - p', '#ffd900'), (1, 'turns back\nprob p', '#3380ff')):
    px = xh[hyp][t1 + 5]; ax[2].add_patch(Circle((px, y[t1 + 5]), 4, fill=False, edgecolor=col, linewidth=2, linestyle=(0, (2, 1.6))))
    ax[2].text(px, y[t1 + 5] + 9.5, lbl, color=col, fontsize=8.5, fontweight=600, ha='center', va='center', linespacing=1.25)
ax[2].text(c, 32, 'next frames:\neither side', color='#1b1b1f', fontsize=10, fontweight=600, ha='center', va='center')
ax[3].text(c, 61.5, 'it turned back this time', color='#1b1b1f', fontsize=9.5, fontweight=600, ha='center', va='center')
for a in ax[:3]:
    pass
fig.suptitle('The world: one ball, one wall, a dial, a cue light', x=.012, ha='left', fontsize=15, fontweight=600, y=.98)
note(fig, 'Real 64 x 64 frames from test clip A (nearest-neighbour upscale). Both branches hide the ball for the same time T, so only the reappearance side differs.')
fig.tight_layout(rect=(0, .04, 1, .94)); save(fig, 'fig09_world_anatomy')
