"""Shared figure style: Google Sans, validated categorical palette, seed-aware data helpers."""
import os, glob, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
for f in glob.glob(os.path.expanduser('~/.local/share/fonts/GoogleSans-*.ttf')): fm.fontManager.addfont(f)
INK, INK2, MUTE, SURF, GRID = '#0b0b0b', '#52514e', '#8a8984', '#fcfcfb', '#e7e6e2'
plt.rcParams.update({'font.family': 'Google Sans', 'font.size': 11, 'axes.edgecolor': '#b9b8b2', 'axes.labelcolor': INK2, 'axes.titlesize': 14, 'axes.titleweight': 600,
    'axes.titlelocation': 'left', 'axes.titlepad': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8,
    'axes.axisbelow': True, 'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'text.color': INK,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False, 'legend.frameon': False, 'legend.fontsize': 10, 'figure.dpi': 110})
M = ['gru', 'tfull', 'ssm', 't16', 't8', 'slot']
NAME = dict(gru='GRU', tfull='TF-full', ssm='SSM', t16='TF-16', t8='TF-8', slot='Slot')
COL = dict(gru='#2a78d6', tfull='#eb6834', ssm='#1baf7a', t16='#6250d6', t8='#e87ba4', slot='#eda100')   # validated order, see dataviz validator
AGREY = '#9c9a93'
K = 8
A = lambda e: e[:, 6:6 + K]; F = lambda e: e[:, 6 + K:6 + 2 * K]
def sel(e, p, ell, T=(0, 999)):
    m = (e[:, 5] > 0) & (e[:, 4] >= 16) & (e[:, 0] == p) & (e[:, 1] == ell) & (e[:, 3] >= T[0]) & (e[:, 3] < T[1]); return e[m]
def load(m):
    """list of event arrays, one per available seed"""
    return [np.load(f'results3/{m}c_s{s}.npz')['events'] for s in range(3) if os.path.exists(f'results3/{m}c_s{s}.npz')]
EV = {m: load(m) for m in M}
A8 = A(sel(EV['gru'][0], .5, 0))[:, 7].mean()
def save(fig, name):
    os.makedirs('presentation/figs', exist_ok=True)
    fig.savefig(f'presentation/figs/{name}.png', dpi=300); fig.savefig(f'presentation/figs/{name}.pdf')
    pd = os.environ.get('PAPER_DIR')                       # PAPER_DIR=dir: also a copy for the report, without the grey footnote (the caption carries it), cropped tight
    if pd:
        for t in [t for t in fig.texts if t.get_gid() == 'note']: t.remove()
        os.makedirs(pd, exist_ok=True); fig.savefig(f'{pd}/{name}.pdf', bbox_inches='tight', pad_inches=.03)
    plt.close(fig); print('saved', name)
def note(fig, s, y=.012):
    fig.text(.012, y, s, fontsize=9, color=MUTE, ha='left', va='bottom', gid='note')
def spread(ys, gap):
    """end-label heights {name: y} -> pushed apart by at least `gap` decades (log axis), order kept"""
    out, prev = {}, None
    for k in sorted(ys, key=ys.get):
        y = np.log10(ys[k]); y = y if prev is None or y - prev >= gap else prev + gap; out[k] = 10 ** y; prev = y
    return out
def lab(ax, x, y, s, c, **kw):
    ax.text(x, y, s, color=c, fontsize=kw.pop('fontsize', 10), fontweight=kw.pop('fontweight', 500), **kw)
