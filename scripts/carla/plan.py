"""python3 scripts/carla/plan.py OUT.npz N CKPT [CKPT ...]      (stage 1 of the CARLA closed-loop test; PYTHONPATH=src:scripts/main:scripts/carla)
Samples N episodes per p in {0, .25, .5} from the toy world (same generator as the open-loop tests, no cue), keeps the ones that fit the street scene of scene.py
(pedestrian comes from the right and walks left behind the van, small depth drift, room on the left for the ego lane, no wall bounce before the ego arrives),
draws the ego arrival frame t_a so that the pedestrian stands in the conflict zone at that moment if the car does not brake, and then computes, for every frame t,
the strongest ball mass in the conflict band (units of one ball) from
    vis   the frame at t itself (a car that only looks)                          true  the true next 8 frames (clairvoyant)
    mu    the exact posterior forecast mu* of the next 8 frames (oracle)        s_KEY  the forecast of each trained model (KEY = checkpoint name, e.g. gruc_s0)
Scores, not flags, are saved: the yield rule (score >= TAU) and the brake latch are applied later (scene.latch), so TAU can change without rerunning.
The forecasts at frame t use frames <= t only (all cores are causal), so one pass over the whole clip equals running the planner online.
CPU=1 runs without a GPU (slow, for tests)."""
import os, sys
if os.environ.get('CPU'):                                          # load hw.py with dev = 'cpu' (same trick as scripts/main/evaluate_rollout.py)
    import importlib.util, types
    _o = importlib.util.find_spec('hw').origin; _m = types.ModuleType('hw'); _m.__file__ = _o
    exec(compile(open(_o).read().replace("dev = 'cuda'", "dev = 'cpu'"), _o, 'exec'), _m.__dict__); sys.modules['hw'] = _m
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hw3 import *
from hw4 import mk
import scene as sc

PSET = (0., .25, .5); BATCH = int(os.environ.get('BATCH', 256))
PXT = (torch.arange(sc.S, device=dev, dtype=torch.float32) + .5)


def bandmass(Z, col, one):
    """Z (B,H,3,S,S) frames -> (B,H) ball mass in the conflict band, in balls. Same mass as scripts/main/evaluate_drive.py (red minus green, HUD rows left out)."""
    return ((Z[:, :, 0] - Z[:, :, 1]).clamp(0)[:, :, sc.HUD:] * col[:, None, None, :]).sum((2, 3)) / one


def future_max(m):
    """m (B,L) per-frame band mass of some frame source -> (B,L): max over h = 1..KH of m[t+h] (only the h that exist)."""
    B, Lh = m.shape; out = torch.zeros_like(m)
    for h in range(1, sc.KH + 1): out[:, :Lh - h] = torch.maximum(out[:, :Lh - h], m[:, h:])
    return out


@torch.no_grad()
def draw(p, n, seed0):
    """n episodes at ambiguity p, with exactly round(p n) turn-back and the rest go-on. The scene filters keep go-on and turn-back episodes at very different rates (a few per cent against tens of per cent),
    so a plain draw would not give a turn-back share of p. Drawing the two classes separately fixes the share. Returns a list of (batch dict of the kept rows, row indices, per-episode meta dict)."""
    need = {1: int(round(p * n))}; need[0] = n - need[1]; got = {0: 0, 1: 0}; seed, out = seed0, []
    while got[0] < need[0] or got[1] < need[1]:
        assert seed - seed0 < 20000, 'too many batches without enough episodes'
        d = make(BATCH, seed, p=p, mode='test', ell=0, wr=(sc.W_PX, sc.W_PX)); rng = np.random.default_rng([seed, int(p * 100)]); seed += 1
        m = d['ok'] & (d['xs'] > d['c']) & (d['vx'] < 0) & (d['c'] >= 30) & (d['vy'].abs() <= .25) & (d['t1'] >= 16)
        rows, meta = [], []
        for b in torch.nonzero(m).flatten().tolist():
            cl = int(d['b'][b, 0])
            if got[cl] >= need[cl]: continue
            v = float(-d['vx'][b]); t1 = int(d['t1'][b]); u = rng.uniform(.1, .55)
            ta = t1 + int(round(sc.lead_frames(v, u)))
            if ta > 56: continue
            x = d['x'][b, :ta + 11]
            if x.min() < sc.R + 1: continue                                             # no bounce off the LEFT wall before the car has passed (that wall is 1.5 m from the lane); a bounce off the far right wall is harmless
            rows.append(b); meta.append(dict(t_a=ta, v=v, u=u, seed=seed - 1, row=b)); got[cl] += 1
        if rows:                                                                        # keep only the accepted rows (a full batch holds 200 MB of frames)
            ix = torch.tensor(rows, device=d['X'].device); B0 = d['X'].shape[0]
            out.append(({k: (v[ix] if torch.is_tensor(v) and v.shape[:1] == (B0,) else v) for k, v in d.items()}, list(range(len(rows))), meta))
    return out


@torch.no_grad()
def scores(d, rows, nets):
    """Per-frame band scores (len(rows), L) for the episodes `rows` of batch d."""
    ix = torch.tensor(rows, device=dev); ds = {k: v[ix] for k, v in d.items() if torch.is_tensor(v) and v.shape[:1] == d['X'].shape[:1]}
    B = len(rows); X = ds['X']
    one = (ds['vis'].sum((-1, -2)).amax(1) * .75).clamp_min(1)[:, None]
    xl = ds['c'] - sc.W_PX / 2 - sc.LANE_OFF; col = ((PXT[None] - xl[:, None]).abs() <= sc.BAND).float()          # (B,S)
    vis = bandmass(X, col, one)                                                                                    # (B,L) the frame itself
    res = dict(vis=vis, true=future_max(vis))                                                                      # the true next frames are the same frames
    w, Rh, _ = post_hyp(ds)                                                                                        # w (B,8,L), Rh (B,8,L,3,S,S)
    mh = bandmass(Rh.flatten(0, 1)[:, :], col.repeat_interleave(Rh.shape[1], 0), one.repeat_interleave(Rh.shape[1], 0)).view(B, Rh.shape[1], sc.L)   # (B,8,L)
    mu = torch.zeros(B, sc.L, device=dev)
    for h in range(1, sc.KH + 1): mu[:, :sc.L - h] = torch.maximum(mu[:, :sc.L - h], (w[:, :, :sc.L - h] * mh[:, :, h:]).sum(1))
    res['mu'] = mu
    for key, net in nets.items():
        f = net.first; out = torch.zeros(B, sc.L, device=dev)
        with torch.autocast('cuda', torch.bfloat16):
            z, fs = net.enc(X.flatten(0, 1)); St = net.states(z.view(B, sc.L, -1))
            for t in range(f, sc.L):
                P = net.decK(St[:, t], [q.view(B, sc.L, *q.shape[1:])[:, t] for q in fs]).float()
                out[:, t] = bandmass(P, col, one).amax(1)
        res['s_' + key] = out
    return res, ds


def load_nets(paths):
    nets = {}
    for pth in paths:
        ck = torch.load(pth, map_location=dev); key = os.path.basename(pth).split('.')[0]; kind = ck.get('kind') or key.split('_')[0].rstrip('c')
        net = mk(kind).to(dev); net.load_state_dict(ck['sd']); net.eval(); nets[key] = net
    return nets


def run(out, n, paths, seed0=5_000_000):
    nets = load_nets(paths); cols = {}; meta = {k: [] for k in ('p', 'go', 't1', 'th', 'T', 'c', 't_a', 'v', 'u', 'seed', 'row')}
    xs, ys = [], []
    for p in PSET:
        got = 0
        for d, rows, mt in draw(p, n, seed0 + int(p * 1000) * 100):
            r, ds = scores(d, rows, nets)
            for k, v in r.items(): cols.setdefault(k, []).append(v.float().cpu().numpy())
            meta['p'] += [p] * len(rows); meta['go'] += (1 - d['b'][rows, 0]).long().tolist(); meta['t1'] += d['t1'][rows].tolist(); meta['th'] += d['th'][rows].tolist()
            meta['T'] += d['T'][rows].tolist(); meta['c'] += d['c'][rows].tolist()
            for k in ('t_a', 'v', 'u', 'seed', 'row'): meta[k] += [m[k] for m in mt]
            xs.append(ds['x'].cpu().numpy()); ys.append(ds['Y'].cpu().numpy()); got += len(rows)
        print(f'p={p}: {got} episodes', flush=True)
    sv = {k: np.concatenate(v)[:] for k, v in cols.items()}; sv.update({k: np.array(v) for k, v in meta.items()}); sv['x'] = np.concatenate(xs); sv['y'] = np.concatenate(ys)
    # keep exactly n per p (the last batch can overshoot)
    keep = np.concatenate([np.nonzero(sv['p'] == p)[0][:n] for p in PSET]); sv = {k: v[keep] for k, v in sv.items()}
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True); np.savez(out, **sv); print('saved', out, {k: v.shape for k, v in sv.items() if k in ('vis', 'mu', 'x')})
    return sv


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
