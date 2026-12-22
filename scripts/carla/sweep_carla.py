"""python3 scripts/carla/sweep_carla.py DIR [--fig NAME]      (from the repo root; numpy + matplotlib)
Yield-threshold sweep of the CARLA closed loop (street 2, p = 0.5): DIR holds out_tau<T>.npz from  replay.py spot_b.json plan.npz OUT --tau T --p 0.5.
Prints, per threshold and planner, the hits (% of the 100 go-on episodes) and the needless stops (% of the 100 turn-back episodes), models as seed mean and range,
then the fewest needless stops each planner reaches with no hit. Draws hits against needless stops (the closed-loop version of fig16, left panel)."""
import sys, os, re, glob, argparse
import numpy as np
sys.path.insert(0, 'scripts/plot'); from style import *          # Google Sans, palette COL / NAME / M, save()

ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--fig', default='fig32_carla_sweep'); a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.dir, 'out_tau*.npz')), key=lambda f: float(re.search(r'tau([\d.]+)\.npz', f).group(1)))
taus = np.array([float(re.search(r'tau([\d.]+)\.npz', f).group(1)) for f in files])


def rates(O, key):
    """(hit %, needless-stop %, mean delay of the turn-back episodes in s) of one planner key in one out file."""
    R, cols, pl = O['rows'], list(O['cols']), list(O['planners']); c = {n: j for j, n in enumerate(cols)}
    r = R[R[:, 1] == pl.index(key)]; ep = r[:, 0].astype(int); go = O['go'][ep] == 1
    nv = R[R[:, 1] == pl.index('never')]; tn = dict(zip(nv[:, 0].astype(int), nv[:, c['t_pass']]))
    d = np.array([tp - tn[e] for e, tp in zip(ep[~go], r[~go, c['t_pass']])])
    return 100 * r[go, c['collided']].mean(), 100 * r[~go, c['stopped']].mean(), float(np.nanmean(d))


OUT = [dict(np.load(f)) for f in files]
assert all(np.isclose(O['tau'], t) for O, t in zip(OUT, taus))
REF = [('mu', 'oracle'), ('vis', 'looks only'), ('true', 'clairvoyant')]
res = {k: np.array([rates(O, k) for O in OUT]) for k, _ in REF}                                   # (n_tau, 3)
seeds = {m: np.array([[rates(O, f's_{m}c_s{s}') for O in OUT] for s in range(3)]) for m in M}  # (3, n_tau, 3)

print('threshold  ' + '  '.join(f'{t:>5g}' for t in taus))
for k, nm in REF:
    print(f'{nm:12s} hits ' + ' '.join(f'{v:5.0f}' for v in res[k][:, 0])); print(f'{"":12s} stop ' + ' '.join(f'{v:5.0f}' for v in res[k][:, 1]))
for m in M:
    s = seeds[m]
    print(f'{NAME[m]:12s} hits ' + ' '.join(f'{v:5.1f}' for v in s[:, :, 0].mean(0)) + '   max ' + ' '.join(f'{v:3.0f}' for v in s[:, :, 0].max(0)))
    print(f'{"":12s} stop ' + ' '.join(f'{v:5.1f}' for v in s[:, :, 1].mean(0)) + '   range ' + ' '.join(f'{lo:.0f}-{hi:.0f}' for lo, hi in zip(s[:, :, 1].min(0), s[:, :, 1].max(0))))
print('\nfewest needless stops with no hit (over the swept thresholds), and the threshold that gives it')
def best(h, st):
    ok = np.nonzero(h == 0)[0]; return (st[ok].min(), taus[ok[np.argmin(st[ok])]]) if len(ok) else (np.nan, np.nan)
for k, nm in REF: print(f'  {nm:12s} {best(res[k][:, 0], res[k][:, 1])[0]:5.0f}%  at {best(res[k][:, 0], res[k][:, 1])[1]:g}')
for m in M:
    b = [best(seeds[m][s, :, 0], seeds[m][s, :, 1]) for s in range(3)]
    print(f'  {NAME[m]:12s} seeds ' + ', '.join(f'{v:.0f}% at {t:g}' for v, t in b))

# ---- figure: needless stops and hits against the yield threshold (models: seed mean, thin lines = seeds)
fig, ax = plt.subplots(1, 2, figsize=(12.2, 5.4), sharex=True)
for j, (a_, ttl, ylab) in enumerate(zip(ax, ('Needless stops', 'Hits'), ('of the 100 turn-back episodes (%)', 'of the 100 go-on episodes (%)'))):
    col = 1 - j                                                         # column of rates(): 0 = hits, 1 = stops
    for m in M:
        s_ = seeds[m]
        for r in s_: a_.plot(taus, r[:, col], color=COL[m], linewidth=.9, alpha=.3, zorder=3)
        a_.plot(taus, s_[:, :, col].mean(0), color=COL[m], linewidth=2.2, marker='o', markersize=3.5, zorder=4, label=NAME[m])
    a_.plot(taus, res['mu'][:, col], color=INK, linestyle=(0, (4, 3)), linewidth=2.6, zorder=6, label='oracle')
    if j == 1: a_.plot(taus, res['vis'][:, col], color=AGREY, linewidth=2.2, marker='o', markersize=3.5, zorder=5, label='looks only')
    a_.axvline(.25, color=INK2, linewidth=1, linestyle=(0, (1, 2)), zorder=2); a_.set_title(ttl, fontsize=13); a_.set_ylabel(ylab); a_.set_xlabel('yield threshold (balls of forecast mass in the lane)')
    a_.set_ylim(-3, 103); a_.set_xlim(taus.min() - .01, taus.max() + .01)
ax[0].text(.243, 40, 'threshold of the table (0.25)', fontsize=9.5, color=INK2, ha='right', va='center', rotation=90)
ax[1].text(.3, 33, 'looks only: 12 to 100% at every threshold', fontsize=10, color=INK2, ha='left'); ax[1].text(.27, 9, 'oracle and all six models: 0 to 11%', fontsize=10, color=INK2, ha='left')
fig.legend(handles=ax[1].get_legend_handles_labels()[0], labels=ax[1].get_legend_handles_labels()[1], ncol=8, loc='lower center', bbox_to_anchor=(.5, .06), fontsize=10.5, handlelength=1.8, columnspacing=1.6)
note(fig, f'CARLA street 2, p = 0.5, {len(taus)} thresholds from {taus.min():g} to {taus.max():g}. Models: mean of three seeds, thin lines are the seeds. The oracle is the exact forecast under the same rule.')
fig.tight_layout(rect=(0, .1, 1, 1)); save(fig, a.fig)
