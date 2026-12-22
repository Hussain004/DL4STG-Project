"""python3 scripts/carla/selfcheck.py PLAN.npz      (CPU=1 PYTHONPATH=src:scripts/main:scripts/carla; no CARLA needed)
Checks the bridge between the toy script and CARLA world coordinates, so that the claim "mu* is exact in the CARLA scene" stays true:
  1. pixel -> world metres (float64) -> stored as float32 at a typical CARLA map offset -> back to pixels: the error must be far below a pixel;
  2. the frames rendered from the round-trip positions equal the original frames (the posterior keeps a hypothesis only if its frame matches within 5e-4);
  3. the posterior weights computed on those frames are the same, so mu* and the oracle scores do not change;
  4. the planner arithmetic: lane band columns, ego start position and arrival time agree with the plan (the ego reaches the crossing line at frame t_a if it never brakes)."""
import os, sys
if os.environ.get('CPU'):
    import importlib.util, types
    _o = importlib.util.find_spec('hw').origin; _m = types.ModuleType('hw'); _m.__file__ = _o
    exec(compile(open(_o).read().replace("dev = 'cuda'", "dev = 'cpu'"), _o, 'exec'), _m.__dict__); sys.modules['hw'] = _m
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hw3 import *
import scene as sc

OFFSET = np.array([-214.7, 138.2])                       # a typical map coordinate, metres (float32 spacing there is 1.5e-5 m)


def main(path):
    P = dict(np.load(path)); N = len(P['p']); worst_px = 0.; worst_fr = 0.; worst_w = 0.
    x, y = P['x'].astype(np.float64), P['y'].astype(np.float64); xr, yr = np.zeros_like(x), np.zeros_like(y)
    for i in range(N):
        xl = sc.x_lane(P['c'][i]); yc = float(np.interp(P['t_a'][i], np.arange(sc.L), y[i]))
        u, w = sc.to_local(x[i], y[i], xl, yc)                                           # metres in the lane frame
        for th in (0., 37.5, 90., 213.):                                                 # any road heading
            t = np.radians(th); fwd = np.array([np.cos(t), np.sin(t)]); rgt = np.array([-np.sin(t), np.cos(t)])
            wx = (OFFSET[0] + fwd[0] * w + rgt[0] * u).astype(np.float32); wy = (OFFSET[1] + fwd[1] * w + rgt[1] * u).astype(np.float32)   # what CARLA stores
            rel = np.stack([wx.astype(np.float64) - OFFSET[0], wy.astype(np.float64) - OFFSET[1]], 1); u2, w2 = rel @ rgt, rel @ fwd
            a, b = sc.to_pixel(u2, w2, xl, yc); worst_px = max(worst_px, float(np.abs(a - x[i]).max()), float(np.abs(b - y[i]).max()))
            if th == 37.5: xr[i], yr[i] = a, b
    print(f'1. world round trip over {N} episodes and 4 headings: worst pixel error {worst_px:.2e} px', 'OK' if worst_px < 1e-3 else 'FAIL')
    Wt = torch.full((N,), sc.W_PX); c = torch.tensor(P['c'], dtype=torch.float32); pv = torch.tensor(P['p'], dtype=torch.float32)
    none = torch.full((N,), -1, dtype=torch.long); b0 = torch.zeros(N, 1)
    Y0 = torch.tensor(y, dtype=torch.float32); Y1 = torch.tensor(yr, dtype=torch.float32)
    F0, _ = render2(torch.tensor(x, dtype=torch.float32)[:, None], Y0, c, Wt, pv, none, b0); F1, _ = render2(torch.tensor(xr, dtype=torch.float32)[:, None], Y1, c, Wt, pv, none, b0)
    worst_fr = float((F0 - F1).abs().max()); print(f'2. frames from the round-trip positions: max abs difference {worst_fr:.2e} (posterior tolerance 5e-4)', 'OK' if worst_fr < 5e-4 else 'FAIL')
    def post(F, Yy):
        d = dict(X=F[:, 0], xs=torch.tensor(x[:, 0], dtype=torch.float32), vx=torch.tensor(x[:, 1] - x[:, 0], dtype=torch.float32), c=c, Y=Yy, W=Wt, p=pv, cue_t=none)
        return post_hyp(d)[0]
    w0, w1 = post(F0, Y0), post(F1, Y1); worst_w = float((w0 - w1).abs().max())
    print(f'3. posterior weights on the original and the round-trip frames: max abs difference {worst_w:.2e}; every episode keeps >= 1 consistent hypothesis:',
          'OK' if worst_w < 1e-6 and bool((w1.sum(1) > .99).all()) else 'FAIL')
    # 4. planner arithmetic
    ok = True
    for i in range(N):
        xl = sc.x_lane(P['c'][i]); cols = sc.band_cols(xl)
        if not (cols.sum() >= 2 * sc.BAND - 1 and abs(PX_C(cols) - xl) < 1): ok = False
        s = sc.ego_start(P['t_a'][i], 2.4); t_arr = (-s - 2.4) / sc.V0 / sc.DT
        if abs(t_arr - P['t_a'][i]) > 1e-9: ok = False
    print('4. band columns and ego start/arrival arithmetic:', 'OK' if ok else 'FAIL')


def PX_C(m): return float((sc.PX * m).sum() / m.sum())


if __name__ == '__main__':
    main(sys.argv[1])
