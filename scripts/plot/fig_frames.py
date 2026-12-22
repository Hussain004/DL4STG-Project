"""Frames of one simulated clip per world (Fig. 2 of the report): reports/final/figs/fig31_frames.pdf. Run from the repo root:
    CPU=1 PYTHONPATH=src python3 scripts/plot/fig_frames.py          (leave CPU out on a GPU machine)
The ball paths and the wall come from the generators (hw2.make, hw6.make6)."""
import os, sys, glob, importlib.util, types
if os.environ.get('CPU'):                                          # run without a GPU: load hw.py with dev = 'cpu'
    _o = importlib.util.find_spec('hw').origin; _m = types.ModuleType('hw'); _m.__file__ = _o
    exec(compile(open(_o).read().replace("dev = 'cuda'", "dev = 'cpu'"), _o, 'exec'), _m.__dict__); sys.modules['hw'] = _m
import numpy as np, torch, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import Circle, Rectangle
from matplotlib.colors import to_rgb
import hw3, hw6

for f in glob.glob(os.path.expanduser('~/.local/share/fonts/GoogleSans-*.ttf')): fm.fontManager.addfont(f)
INK, BLUE, AMBER = '#172033', '#2563D1', '#E58A0B'
tint = lambda c, a: tuple(1 - a * (1 - v) for v in to_rgb(c))
plt.rcParams.update({'font.family': 'Google Sans', 'text.color': INK, 'pdf.fonttype': 42, 'figure.facecolor': 'white'})
S, R = 64, 4.0


def pick(world):
    for seed in range(40, 400):
        if world == 1: d = hw3.make(40, seed, p=.5, mode='test'); ok = d['ok'] & (d['T'] >= 8) & (d['T'] <= 14) & (d['t1'] >= 24) & (d['t1'] <= 50)
        else: d = hw6.make6(40, seed, p=.5, mode='test'); ok = d['ok'] & (d['T'] >= 8) & (d['T'] <= 14) & (d['t1'] >= 24) & (d['t1'] <= 50) & (d['nunres'] == 2)
        if ok.any(): return d, int(ok.nonzero()[0, 0])
    raise SystemExit('no clip found')


def draw(ax, d, i, t, world, paper=False):
    BALL, WALL, DIAL = ('#cd2a2a', '#b4b6bc', '#cfd0d4') if paper else (BLUE, tint(INK, .85), tint(INK, .35))
    ax.add_patch(Rectangle((0, 0), S, S, fc='white', ec=tint(INK, .3), lw=1)); ax.add_patch(Rectangle((8, 1), 4 + 40 * float(d['p'][i]), 3, fc=DIAL, ec='none'))   # HUD dial
    c, W = float(d['c'][i]), float(d['W'][i])
    balls = [(d['x'][i, t], d['Y'][i, t])] if world == 1 else [(d['x0'][i, t], d['Y0'][i, t]), (d['x1'][i, t], d['Y1'][i, t])]
    for x, y in balls: ax.add_patch(Circle((float(x), float(y)), R, fc=BALL, ec='none', zorder=2))
    ax.add_patch(Rectangle((c - W / 2, 6), W, S - 6, fc=WALL, ec='none', zorder=3))
    ax.set_xlim(0, S); ax.set_ylim(S, 0); ax.set_aspect('equal'); ax.axis('off')


def paper():
    out = os.path.join('reports', 'final', 'figs'); os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(3.5, 1.62), gridspec_kw=dict(wspace=.05, hspace=.28))
    for r, world in enumerate((1, 2)):
        d, i = pick(world); th, t1 = int(d['th'][i]), int(d['t1'][i]); ts = [max(th - 6, 0), th + 1, (th + t1) // 2, t1 - 1, t1 + 5]
        for a, t in zip(axes[r], ts): draw(a, d, i, min(t, 63), world, paper=True)
        axes[r, 0].text(-.1, .5, ('one ball', 'two\nballs')[r], transform=axes[r, 0].transAxes, ha='right', va='center', fontsize=7.5, color=INK)
    for a, s_ in zip(axes[0], ('moving', 'hides', 'hidden', 'hidden', 'back')): a.set_title(s_, fontsize=7.5, color=INK, pad=3)
    fig.savefig(os.path.join(out, 'fig31_frames.pdf'), bbox_inches='tight', pad_inches=.03); print('saved fig31_frames')


if __name__ == '__main__': paper()
