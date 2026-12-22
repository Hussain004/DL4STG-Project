"""python3 scripts/main/evaluate_belief.py CKPT  -> results3/belief/NAME.npz     The four per-event metrics of the proposal, on the same test events as evaluate3.py / evaluate_drive.py (same seeds, same row order).
All of them look at the 8 forecast frames made at t* = t1-1 (ball still hidden), rows below the HUD only. Ball map of a frame = per-pixel ball coverage (R-G)/.75, clamped to [0,1] (wall, background and dial have R=G).
Forecast pixels below 5% ball colour count as background (noise floor: without it a GRU forecast at p=0 shows ~.25 ball of faint noise off the posterior support, with it ~.05).
  belief error : total variation between the normalised ball map of the forecast and of mu* (= the posterior marginal of the ball, the posterior is exact). NaN if mu* shows < .25 ball; 1 if the forecast shows < .05 ball.
  phantom      : forecast ball mass where mu* has none (mu* support dilated by 1 px), in balls and as a fraction of the forecast ball mass (NaN if the forecast shows < .05 ball).
  reappearance : success = the forecast ball is within 3 px of the true ball (the pilot's ball_stats rule: pixels below 25% ball colour ignored, only pixels clear of the wall, true ball >= 5 px visible,
                 forecast mass >= .3 x true mass). The same rule on mu* is the oracle reference (at p>0 it is below 1: a two-branch mean has its centroid between the branches).
  probe        : ridge probe from the memory state at t* (events of the first 12 chunks of every condition) to the ball x, y, vx, vy at the last visible frame before the wall (t_hide-1) and the frames hidden so far.
                 60/20/20 split, ridge strength per target chosen on validation, TEST predictions saved; analyse per T with analyze_belief.py.
events cols: p, ell_cond, ell_actual, T, t1, valid, goes_on, then tv, phantom balls, phantom fraction, forecast mass, mu* mass, true mass, success, oracle success (KH values each, masses in balls)"""
import sys, os, numpy as np, torch
import torch.nn.functional as Fn
from hw3 import *
from hw import strip_cov
from evaluate3 import CONDS, BS
from evaluate_drive import drive_batch
from hw4 import mk
QUICK = int(os.environ.get('QUICK', 0))                                            # QUICK=2: 2 chunks per condition, a smoke test (saves nothing)

cov = lambda Z: ((Z[:, :, 0] - Z[:, :, 1]) / .75).clamp(0, 1)[:, :, HUD:]          # (B,KH,S-HUD,S) ball coverage
FLOOR = .05
thr = lambda q: ((q - .25) / .75).clamp(0, 1)
PXr = PX[HUD:]


def centroid(m):
    ms = m.sum((-1, -2)); return torch.stack([(m * PX.view(1, 1, 1, S)).sum((-1, -2)), (m * PXr.view(1, 1, -1, 1)).sum((-1, -2))], -1) / ms.clamp_min(1e-6)[..., None], ms


@torch.no_grad()
def metrics(d, r):
    B = d['X'].shape[0]; ar = torch.arange(B, device=dev); hs = r['i'][:, None] + torch.arange(1, KH + 1, device=dev)
    one = d['vis'].sum((-1, -2)).amax(1).clamp_min(1)[:, None]                                # pixels of one fully visible ball
    mP, mM, mY = cov(r['P']), cov(r['mu']), cov(r['Y']); mP = mP * (mP >= FLOOR)                  # faint forecast noise (< 5% ball colour per pixel) counts as background
    sP, sM, sY = mP.sum((-1, -2)), mM.sum((-1, -2)), mY.sum((-1, -2))
    tv = .5 * (mP / sP.clamp_min(1e-6)[..., None, None] - mM / sM.clamp_min(1e-6)[..., None, None]).abs().sum((-1, -2))
    tv = torch.where(sP < .05 * one, torch.ones_like(tv), tv); tv = torch.where(sM < .25 * one, torch.full_like(tv, float('nan')), tv)
    supp = Fn.max_pool2d((mM > 1e-3).float().flatten(0, 1)[:, None], 3, 1, 1).view_as(mM)
    ph = (mP * (1 - supp)).sum((-1, -2)); phf = torch.where(sP < .05 * one, torch.full_like(ph, float('nan')), ph / sP.clamp_min(1e-6))
    keep = (strip_cov(d['c'] - d['W'] / 2, d['W']) <= 1e-6).float()[:, None, None, :]          # (B,1,1,S) pixels clear of the wall
    tvis = d['vis'][ar[:, None], hs][:, :, HUD:] * keep
    def found(m):
        a = thr(m) * keep; t = thr(tvis); (ca, ma), (ct, mt) = centroid(a), centroid(t)
        ok = (mt >= 5) & (ma >= .3 * mt) & ((ca - ct).norm(dim=-1) <= 3)
        return torch.where(mt >= 5, ok.float(), torch.full_like(ma, float('nan')))
    return torch.cat([tv, ph / one, phf, sP / one, sM / one, sY / one, found(mP), found(mM)], 1)


@torch.no_grad()
def run_belief(net):
    ev, pr = [], []
    for pi, p in enumerate(PS):
        for ci, ell in enumerate(CONDS):
            for ch in range(QUICK or (12 if ell <= 16 else 40)):
                d = make(BS, seed=1_000_000 * (pi + 1) + 10_000 * ci + ch, p=p, mode='test', ell=ell); r = drive_batch(net, d)
                ev.append(torch.cat([torch.stack([torch.full_like(d['T'], p, dtype=torch.float32), torch.full_like(d['T'], ell, dtype=torch.float32), r['lag'].float(),
                                                  d['T'].float(), d['t1'].float(), r['good'].float(), r['go']], 1), metrics(d, r)], 1).cpu())
                if ch < 12:                                                                       # probe set
                    B = d['X'].shape[0]; ar = torch.arange(B, device=dev); te = (d['th'] - 1).clamp(1)
                    ok = r['good'] & (d['th'] >= 2)
                    tg = torch.stack([d['x'][ar, te], d['Y'][ar, te], d['x'][ar, te] - d['x'][ar, te - 1], d['Y'][ar, te] - d['Y'][ar, te - 1], (r['i'] - d['th'] + 1).float()], 1)
                    pr.append((r['St'][ok].cpu(), tg[ok].cpu(), d['T'][ok].float().cpu(), torch.full((int(ok.sum()),), p)))
    St, tg, T, pp = (torch.cat(z) for z in zip(*pr))
    return torch.cat(ev).numpy(), probe(St, tg), T.numpy(), pp.numpy()


def probe(X, Y, lams=(1e-3, 1e-2, 1e-1, 1., 1e1, 1e2, 1e3, 1e4)):
    """ridge per target, features standardised on the train split; returns (n,5,3): true, test-set prediction (NaN off the test split), chosen lambda"""
    n = len(Y); g = torch.Generator().manual_seed(0); idx = torch.randperm(n, generator=g); a, b = int(.6 * n), int(.8 * n)
    X = X.double().to(dev); Y = Y.double().to(dev); tr, va, ts = idx[:a].to(dev), idx[a:b].to(dev), idx[b:].to(dev)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; X = torch.cat([(X - mu) / sd, torch.ones(n, 1, device=dev, dtype=X.dtype)], 1)
    G, XY = X[tr].T @ X[tr], X[tr].T @ Y[tr]; I = torch.eye(X.shape[1], device=dev, dtype=X.dtype); I[-1, -1] = 0
    out = torch.full((n, Y.shape[1], 3), float('nan'), dtype=torch.float64); out[:, :, 0] = Y.cpu()
    for k in range(Y.shape[1]):
        best = None
        for lam in lams:
            w = torch.linalg.solve(G + lam * I, XY[:, k]); e = ((X[va] @ w - Y[va, k]) ** 2).mean().item()
            if best is None or e < best[0]: best = (e, lam, w)
        out[ts.cpu(), k, 1] = (X[ts] @ best[2]).cpu(); out[:, k, 2] = best[1]
    return out.numpy()


if __name__ == '__main__':
    ck = torch.load(sys.argv[1]); kind = ck.get('kind') or os.path.basename(sys.argv[1]).split('_')[0].rstrip('c')
    net = mk(kind).to(dev); net.load_state_dict(ck['sd']); net.eval(); tag = os.path.basename(sys.argv[1]).split('.')[0]
    ev, pb, T, pp = run_belief(net); os.makedirs('results3/belief', exist_ok=True)
    if not QUICK: np.savez(f'results3/belief/{tag}.npz', events=ev, probe=pb, probe_T=T, probe_p=pp)
    g = ev[(ev[:, 5] > 0) & (ev[:, 4] >= 16)]; c = lambda j: 7 + j * KH
    print(tag, 'rows', len(ev), 'valid', len(g), '| probe n', int((~np.isnan(pb[:, 0, 1])).sum()), 'test of', len(pb))
    for p in PS:
        s = g[g[:, 0] == p]; f = lambda j: ' '.join(f'{v:5.2f}' for v in np.nanmean(s[:, c(j):c(j) + KH], 0))
        print(f'  p={p} n={len(s)}\n    TV     {f(0)}\n    phantom {f(1)}\n    success {f(6)}\n    oracle  {f(7)}')
    t = ~np.isnan(pb[:, 0, 1]); y, yh = pb[t, :, 0], pb[t, :, 1]
    print('  probe TEST R2 x, y, vx, vy, hidden:', np.round(1 - ((y - yh) ** 2).mean(0) / y.var(0), 3).tolist(), '| lambda', pb[0, :, 2].tolist())
