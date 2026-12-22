"""Does the exact posterior mu* equal the conditional mean of the simulator?
    CPU=1 python3 scripts/checks/test_posterior_mc.py [one|two] [quick]        (CPU=1 patches hw.dev to 'cpu' without touching hw.py)
Asked for by the TA: check the analytic posterior against simulated trajectories before using it as the reference for everything else.
 (a) a scalar float64 re-implementation of the dynamics (plain loops, written from the world definition) gives the same ball path as
     traj / traj6, and the closed-form y fold gives the same path as step-by-step bouncing
 (b) orthogonality on simulated test events. If mu* is E[y | past], then for ANY predictor f that uses only the past
         E < y - mu*, mu* - f > = 0          (the cross term of the split total = A + F)
     We test copy-last, the no-turn branch, a uniform mixture of the still-possible hypotheses (right support, wrong weights),
     an old frame, and a blend. Event selection, frame matching and the prior are all inside this test. Reported as z = mean / s.e.
 (c) negative controls: a posterior with the WRONG prior p' must fail the same test (z far from 0), so the test has power."""
import os, sys, time, importlib.util, types
import numpy as np

if os.environ.get('CPU'):                                              # run without a GPU: load hw.py with dev = 'cpu'
    _o = importlib.util.find_spec('hw').origin
    _m = types.ModuleType('hw'); _m.__file__ = _o
    exec(compile(open(_o).read().replace("dev = 'cuda'", "dev = 'cpu'"), _o, 'exec'), _m.__dict__); sys.modules['hw'] = _m
import torch
WORLD = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('one', 'two') else 'one'
QUICK = 'quick' in sys.argv
if WORLD == 'one':
    from hw3 import *
    NBH, NBALL = NB, 1
else:
    from hw6 import *
    NBH, NBALL = NB2, 2
torch.manual_seed(0)
msum = lambda a, b=None: ((a * (a if b is None else b)) * KEEP).sum((-1, -2, -3))


# ---------------------------------------------------------------- (a) scalar re-implementation
def ref_x(xs, vx, c, b, nb):
    """ball x for one latent set, plain python floats. b = turn bits of the first nb passages of the wall centre c."""
    x, v, k, out = float(xs), float(vx), 0, [float(xs)]
    for _ in range(1, L):
        xn = x + v
        cr = (x - c) * (xn - c) < 0
        if cr: k += 1
        if cr and k <= nb and b[k - 1] > .5: xn = 2 * c - xn; v = -v          # turn: mirror image about c, reverse
        if xn < R: xn = 2 * R - xn; v = -v                                    # box edges
        elif xn > S - R: xn = 2 * (S - R) - xn; v = -v
        x = xn; out.append(x)
    return out


def ref_y(y0, vy, lo, hi):
    y, v, out = float(y0), float(vy), [float(y0)]
    for _ in range(1, L):
        y += v
        if y < lo: y = 2 * lo - y; v = -v
        elif y > hi: y = 2 * hi - y; v = -v
        out.append(y)
    return out


def test_dynamics():
    B = 400
    if WORLD == 'one': d = sample(B, .5, seed=11); lat = [(d['xs'], d['vx'], d['ys'], d['vy'], 0)]
    else: d = sample6(B, .5, seed=11); lat = [(d['xs0'], d['vx0'], d['ys0'], d['vy0'], 0), (d['xs1'], d['vx1'], d['ys1'], d['vy1'], 1)]
    t = torch.arange(L, device=dev, dtype=torch.float32); worst = bad = n = 0
    for xs, vx, ys, vy, j in lat:
        b = d['b'][:, j * NBH:(j + 1) * NBH] if WORLD == 'two' else d['b']
        x = (traj(xs, vx, d['c'], b[:, None])[0] if WORLD == 'one' else traj6(xs, vx, d['c'], b[:, None])[0])[:, 0].cpu().double().numpy()
        Y = fold(ys[:, None] + vy[:, None] * t, HUD + R, S - R).cpu().double().numpy()
        for i in range(B):
            r = np.array(ref_x(xs[i].item(), vx[i].item(), d['c'][i].item(), b[i].tolist(), NBH)); dx = np.abs(r - x[i]).max(); n += 1
            if dx > 1e-3: bad += 1                                           # a sign flip at a crossing is a different path, not rounding
            else: worst = max(worst, dx)
            ry = np.array(ref_y(ys[i].item(), vy[i].item(), HUD + R, S - R)); assert np.abs(ry - Y[i]).max() < 1e-3, 'fold differs from step-by-step bouncing'
    print(f'(a) {n} ball paths: scalar float64 vs tensor code, worst rounding gap {worst:.1e} px, paths that differ {bad}; y fold = step-by-step bouncing: ok')
    assert bad <= 1 and worst < 1e-3, 'dynamics differ between the scalar reference and the tensor code'


# ---------------------------------------------------------------- (b), (c) orthogonality battery
def chunk(B, seed, p, ell=0):
    if WORLD == 'one': d = make(B, seed, p=p, mode='test', ell=ell); w, Rh, _ = post_hyp(d)
    else: d = make6(B, seed, p=p, mode='test'); w, Rh, _ = post_hyp6(d)
    X = d['X']; ar = torch.arange(B, device=dev); t1 = d['t1']
    good = d['ok'] & (t1 - 1 >= 16) & (t1 + KH - 1 <= L - 1)
    if not good.any(): return None
    i = (t1 - 1).clamp(16, L - 1 - KH); hs = i[:, None] + torch.arange(1, KH + 1, device=dev)
    at = lambda wt: torch.einsum('bk,bhkcyx->bhcyx', wt, Rh[ar[:, None], :, hs])
    mu = at(w[ar, :, i]); Y = X[ar[:, None], hs]
    cons = ((Rh - X[:, None]).abs().amax((-1, -2, -3)) < 5e-4).float().cummin(-1).values[ar, :, i]          # (B,K) consistent with the past at t*
    ex = lambda fr: fr[:, None].expand(-1, KH, -1, -1, -1)
    preds = {'copy-last': ex(X[ar, i]), 'no-turn branch': Rh[:, 0][ar[:, None], hs], 'uniform mix of possible': at(cons / cons.sum(1, keepdim=True)),
             'frame t*-3': ex(X[ar, i - 3]), 'blend of mu* and copy-last': .5 * (mu + ex(X[ar, i]))}
    b = COMB[None] if WORLD == 'one' else COMB6[None]
    alt = {}                                                                                                   # wrong-prior posteriors
    for pa in ((.5,) if p < .5 else (.25,)):
        pr = torch.where(b > .5, torch.full_like(b, pa), torch.full_like(b, 1 - pa)).prod(-1)                  # (1,K)
        wa = cons * pr; wa = wa / wa.sum(1, keepdim=True).clamp_min(1e-12); alt[f"wrong prior p'={pa}"] = at(wa)
    ci = lambda a, bb: 2 * msum(a, bb)[good]                                                                   # (n,KH) cross term per event
    out = {k: ci(Y - mu, mu - f) for k, f in preds.items()}
    out.update({k: ci(Y - m, m - mu) for k, m in alt.items()})                                                 # expected -2 |m - mu|^2 when m is wrong
    out['_A'] = msum(Y - mu)[good]; out['_dist'] = {k: msum(m - mu)[good] for k, m in alt.items()}
    return out


def run_battery():
    conds = [(p, 0) for p in PS] + ([(.5, 8)] if WORLD == 'one' else [])
    nch = 6 if QUICK else (150 if WORLD == 'one' else 220); B = 12; allok = True
    for p, ell in conds:
        acc = {}; t0 = time.time()
        for ch in range(nch):
            o = chunk(B, 900_000 + 1000 * int(p * 100) + 100 * ell + ch, p, ell)
            if o is None: continue
            for k, v in o.items():
                if k == '_dist': acc.setdefault(k, {}); [acc[k].setdefault(kk, []).append(vv.cpu()) for kk, vv in v.items()]
                else: acc.setdefault(k, []).append(v.cpu())
        A = torch.cat(acc['_A']); n = len(A)
        print(f'p={p}' + (f', cue lag {ell}' if ell else ', no cue') + f': {n} events, mean A at h=8 {A[:, 7].mean():.2f}  ({time.time()-t0:.0f}s)')
        for k, v in acc.items():
            if k in ('_A', '_dist'): continue
            v = torch.cat(v); z = v.mean(0) / (v.std(0) / n ** .5 + 1e-12); wrong = k.startswith('wrong')
            if wrong: dist = torch.cat(acc['_dist'][k]).mean(0)
            tag = 'negative control' if wrong else 'battery'
            print(f'   {k:28s} z at h=1..8: ' + ' '.join(f'{x:7.1f}' for x in z.tolist()) + (f'   (|m-mu*|^2 at h=8: {dist[7]:.2f})' if wrong else ''))
            if wrong and dist[7] > 1: allok &= bool((z[7].abs() > 8).item())          # only when the wrong prior changes mu* (a cue leaves nothing to get wrong)
            else: allok &= bool((z.abs().max() < 4.2).item())
    print('(b) battery: all |z| < 4.2 (a correct mu* gives z ~ N(0,1))   (c) negative controls: wrong-prior posteriors that differ from mu* have |z| > 8 at h=8 ->', 'PASS' if allok else 'FAIL')
    assert allok, 'posterior check failed'


if __name__ == '__main__':
    print(f'world: {WORLD}-ball, device {dev}, quick={QUICK}')
    test_dynamics(); run_battery()
    print('POSTERIOR CHECK PASSED')
