"""python3 scripts/carla/preview.py PLAN.npz EP OUT.png [planner ...]      (numpy + matplotlib, no CARLA, no GPU)
Time-lapse plan view of one episode, drawn from the same script data the CARLA replay uses, with the kinematic stand-in for the car. One panel per planner. The road runs left to right.
Grey box: the parked van. Hatched: the area behind the van that the driver cannot see. Red: the pedestrian (faint while hidden) and its path. Coloured boxes: the car at five moments, getting darker."""
import sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, Circle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import scene as sc
from replay import commands, combined
import kin_replay as kr
for f in ('Regular', 'Medium', 'SemiBold'):
    p = os.path.join(HERE, '..', '..', 'presentation', 'final', 'fonts', f'GoogleSans-{f}.ttf')
    if os.path.exists(p): fm.fontManager.addfont(p)
plt.rcParams['font.family'] = 'Google Sans' if any(f.name == 'Google Sans' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
INK, BLUE, ORANGE, RED, GREY = '#161a22', '#1a73e8', '#ed8100', '#d93025', '#9aa0a6'
LABEL = {'vis': 'Car that only looks at the current frame', 'mu': 'Oracle planner (exact forecast)', 'never': 'Car that never brakes'}


def label(n):
    import re
    if n in LABEL: return LABEL[n]
    m = re.match(r's_(\w+?)c?_s(\d+)$', n); k = dict(gru='GRU', tfull='TF-full', ssm='SSM', t16='TF-16', t8='TF-8', slot='Slot')
    return f'{k.get(m.group(1), m.group(1))} planner (seed {m.group(2)})' if m else n


def main():
    plan = dict(np.load(sys.argv[1])); i = int(sys.argv[2]); out = sys.argv[3]; names = sys.argv[4:] or ['vis', 'mu']
    plan = combined(plan, names); eff = [n if n in ('never', 'vis') else 'c_' + n for n in names]; cmd = commands(plan, eff)
    x, y, c, ta, t1 = plan['x'][i], plan['y'][i], float(plan['c'][i]), int(plan['t_a'][i]), int(plan['t1'][i]); xl = sc.x_lane(c); yc = float(np.interp(ta, np.arange(sc.L), y))
    ep = dict(x=x, y=y, c=c, t_a=ta); res = [kr.run(ep, cmd[i, j]) for j in range(len(names))]
    up, wp = sc.to_local(x, y, xl, yc); u_v = (c - xl) * sc.M_PX; hw = sc.W_PX / 2 * sc.M_PX; ghosts = [t1 - 16, t1 - 4, t1 + 4, ta + 4]; vw = sc.van_w(x, y, c, xl, yc); ph = (vw - 1.05, vw + 1.05)
    fig, ax = plt.subplots(len(names), 1, figsize=(13, 3.9 * len(names)), squeeze=False)
    for r, nm in enumerate(names):
        a = ax[r, 0]; a.set_xlim(-27, 6); a.set_ylim(-10.5, 3.6); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values(): s_.set_color('#d0d4da')
        a.add_patch(Rectangle((-27, -sc.BAND * sc.M_PX), 33, 2 * sc.BAND * sc.M_PX, color=BLUE, alpha=.07, lw=0)); a.axhline(0, color=GREY, lw=.8, ls=(0, (6, 6)))
        a.add_patch(Rectangle((ph[0], -(u_v + hw)), 2.1, 2 * hw, color='#5f6368', zorder=3)); a.text(vw, -u_v, 'parked van', ha='center', va='center', color='white', fontsize=10, rotation=90, zorder=4)
        a.add_patch(Rectangle((ph[1], -(u_v + hw)), 6, 2 * hw, hatch='////', fill=False, ec=GREY, lw=0, alpha=.7, zorder=1)); a.text(ph[1] + 3, -(u_v + hw) - .5, 'hidden from the driver', ha='center', va='top', fontsize=9, color='#5f6368')
        a.plot(wp, -up, color=RED, lw=1.2, ls=':', alpha=.7, zorder=4); col_ = ORANGE if nm == 'vis' else BLUE; rec = res[r]['rec']
        for g, tf in enumerate(ghosts):
            al = .2 + .7 * g / (len(ghosts) - 1); fi = min(tf, sc.L - 1); hidden = abs(up[fi] - u_v) < hw - .1 and wp[fi] > ph[1] - .5
            a.add_patch(Circle((wp[fi], -up[fi]), .25, color=RED, alpha=.3 if hidden else 1., zorder=6)); a.add_patch(Circle((wp[fi], -up[fi]), sc.R * sc.M_PX, fill=False, ec=RED, lw=.8, alpha=.3 if hidden else .7, zorder=6))
            row = rec[min(int(round(tf * sc.DT / .05)), len(rec) - 1)]; brk = bool(cmd[i, r][min(int(tf), sc.L - 1)]); a.add_patch(Rectangle((row[1] - 1.95, -.9), 3.9, 1.8, fc=col_, alpha=al, ec=INK if brk else 'none', lw=1.6, zorder=7))
            a.text(row[1], 1.15 + .95 * (g % 2), f'{tf * sc.DT:.1f} s  {row[2] * 3.6:.0f} km/h', ha='center', va='bottom', fontsize=8.5, color=col_, zorder=8)
        k = res[r]; a.set_title(label(nm) + ':  ' + ('HITS the pedestrian at %.1f m/s' % k['v_impact'] if k['collided'] else 'stops in time, nearest gap %.1f m' % k['min_gap']), loc='left', fontsize=12, color=INK, fontweight='bold')
    fig.suptitle(f'One test episode: pedestrian {"goes on" if plan["go"][i] else "turns back"}, hidden for {int(plan["T"][i])} frames ({plan["T"][i] * sc.DT:.1f} s). Car cruises at {sc.V0:.0f} m/s ({sc.V0 * 3.6:.0f} km/h) and reaches the crossing line at {ta * sc.DT:.1f} s. Dark outline: the car is braking.',
                 fontsize=12, color=INK, x=.01, ha='left', y=.995)
    fig.tight_layout(rect=(0, 0, 1, .975)); fig.savefig(out, dpi=130); print('saved', out)


if __name__ == '__main__':
    main()
