"""python3 scripts/carla/tab_carla.py RESULTS.npz [--out reports/final/tab_carla.tex]      (numpy only)
Writes the closed-loop table of the report from the same summary() as analyze_carla.py, so the table and analysis_carla.txt cannot disagree.
Columns: collisions pooled over all go-on episodes (the three values of p, weighted by their go-on counts); needless stops (the car came to a halt before the line although the pedestrian turned back) at p = 0.25 and 0.5; delay at p = 0.5.
Models show mean +- sd over three seeds."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from analyze_carla import summary

ORDER = ['No braking', 'Looks only', 'Oracle', 'Clairvoyant', 'GRU', 'GRU+SS', 'TF-full', 'SSM', 'TF-16', 'TF-8', 'Slot']


def cell(m, sd, d=0):
    if m != m: return '--'
    return f'{m:.{d}f}' + (f' $\\pm$ {sd:.{d}f}' if sd > 0.05 * 10 ** -d else '')


def pooled(S, key):
    """Per-seed collision rate over all go-on episodes of the three p, as (mean, sd)."""
    n = np.array([S[p]['n_go'] for p in (0., .25, .5)], float); v = np.array([S[p]['groups'][key]['collisions'][2] for p in (0., .25, .5)], float)     # (3 p, seeds)
    r = (n[:, None] * v).sum(0) / n.sum(); return float(r.mean()), float(r.std(ddof=1)) if len(r) > 1 else 0.


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'reports/final/tab_carla.tex'
    args = [a for a in args if a != out]; S = summary(args); g = {p: S[p]['groups'] for p in (0., .25, .5)}; n = S['check']['n_episodes'] // 3
    T = ['\\begin{table}[!t]', f'\\caption{{Closed loop in CARLA, {n} episodes for each $p$, ego speed 5\\,m/s. Collisions: share of the {sum(S[p]["n_go"] for p in (0., .25, .5))} episodes where the pedestrian goes on, all $p$ pooled. '
         'Stops: share of the turn-back episodes where the car halted before the line, a needless stop. Delay: extra time to reach the line in the turn-back episodes at $p=0.5$. Models: mean $\\pm$ sd over three seeds.}',
         '\\label{tab:carla}', '\\centering', '\\footnotesize', '\\setlength{\\tabcolsep}{4pt}', '\\begin{tabular}{@{}lcccc@{}}', '\\toprule',
         ' & Collisions & \\multicolumn{2}{c}{Stops \\%} & Delay s \\\\', '\\cmidrule(lr){3-4}', 'Planner & \\% & $p=0.25$ & $p=0.5$ & $p=0.5$ \\\\', '\\midrule']
    for k in ORDER:
        if k not in g[0.]: continue
        if k == 'Oracle': T.append('\\midrule')
        cm, cs = pooled(S, k); a, b = g[.25][k]['stops'], g[.5][k]['stops']; dl = g[.5][k]['delay']
        T.append(f'{k} & {cell(cm, cs, 1)} & {cell(a[0], a[1])} & {cell(b[0], b[1])} & {cell(dl[0], dl[1], 2)} \\\\')
    T += ['\\bottomrule', '\\end{tabular}', '\\end{table}']; open(out, 'w').write('\n'.join(T) + '\n'); print('wrote', out)


if __name__ == '__main__':
    main()
