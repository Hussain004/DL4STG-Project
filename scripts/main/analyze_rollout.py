"""python3 scripts/main/analyze_rollout.py [DIR] > results3/analysis_rollout.txt      (numpy only; DIR defaults to results3/rollout)
H3 tests: (1) does scheduled sampling (gruss_s*, eps = .25, and gruss5_s*, eps = .5, two passes, see train_ss.py) lower the phantoms a GRU paints when it feeds on its own forecasts (open loop),
compared with the same GRU trained the usual way (gruc_s*)?  (2) the skip ablation: grund_s* is the GRU without its deepest skip (skipnet.py), the same seeds as gruc_s*.  Files come from evaluate_rollout.py (7 header columns, then 8 metric blocks of KH for the direct forecast, 8 for the open-loop
forecast, then F direct and F open, KH each).  Events: valid and t1 >= 16, the same as in every other table.  Per p and horizon: mean +- sd over seeds, and the seed ranges.
A difference counts only when the three seeds of one group lie entirely on one side of the three of the other (disjoint ranges), the rule used everywhere in the report."""
import sys, os, glob
import numpy as np
KH = 8; B8 = 8 * KH; PS = (0., .25, .5); D = sys.argv[1] if len(sys.argv) > 1 else 'results3/rollout'
BLK = dict(tv=0, phantom=1, phantom_frac=2, fmass=3, mu_mass=4, true_mass=5, success=6, oracle=7)
GROUPS = [('gruc', 'GRU (usual training)'), ('gruss', 'GRU + sched. sampling .25'), ('gruss5', 'GRU + sched. sampling .50'), ('grund', 'GRU, no deepest skip')]


def load(g): return [np.load(f)['events'] for f in sorted(glob.glob(f'{D}/{g}_s[0-9].npz'))]
def rows(e): return e[(e[:, 5] > 0) & (e[:, 4] >= 16)]
def blk(e, name, ol): return e[:, 7 + ol * B8 + BLK[name] * KH: 7 + ol * B8 + (BLK[name] + 1) * KH]
def fcol(e, ol): return e[:, 7 + 2 * B8 + ol * KH: 7 + 2 * B8 + (ol + 1) * KH]


def stats(E, fn, p):
    v = np.array([np.nanmean(fn(rows(e)[rows(e)[:, 0] == p]), 0) for e in E]); return v        # (seeds, KH)


def main():
    data = {g: load(g) for g, _ in GROUPS}
    print('H3: phantoms and failure when the GRU runs on its own forecasts (open loop) against the one-shot forecast (direct).  Seeds:', {g: len(v) for g, v in data.items()})
    if not all(data.values()): print('missing files in', D); return
    ref = rows(data['gruc'][0]); print('events per p:', {p: int((ref[:, 0] == p).sum()) for p in PS}, '\n')
    quantities = [('phantom balls, open loop', lambda e: blk(e, 'phantom', 1)), ('phantom balls, direct', lambda e: blk(e, 'phantom', 0)),
                  ('F in pixels, open loop', lambda e: fcol(e, 1)), ('F in pixels, direct', lambda e: fcol(e, 0))]
    for p in PS:
        print(f'== p = {p}')
        for title, fn in quantities:
            print(f'  {title}')
            S = {g: stats(data[g], fn, p) for g, _ in GROUPS}
            for g, name in GROUPS:
                v = S[g]; print(f'    {name:26s} h=1 {v[:, 0].mean():7.3f}   h=4 {v[:, 3].mean():7.3f}   h=8 {v[:, 7].mean():7.3f} +- {v[:, 7].std(ddof=1) if len(v) > 1 else 0:6.3f}   seeds at h=8 {np.round(v[:, 7].astype(float), 3).tolist()}')
            for g, ref_g in (('gruss', 'gruc'), ('gruss5', 'gruc'), ('grund', 'gruc'), ('gruss5', 'gruss')):
                a, b = S[ref_g][:, 7], S[g][:, 7]
                verdict = 'disjoint: LOWER' if b.max() < a.min() else ('disjoint: HIGHER' if b.min() > a.max() else 'ranges overlap: no claim')
                print(f'    -> at h=8, {g} against {ref_g}: {verdict}   (ratio of means = {b.mean() / a.mean():.2f})')
        print()


if __name__ == '__main__':
    main()
