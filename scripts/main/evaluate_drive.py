"""python3 scripts/main/evaluate_drive.py CKPT  -> results3/drive/NAME.npz     Driving view of the same test events as evaluate3.py (same seeds, same row order).
Toy road: the wall is a parked van, the ball is a pedestrian walking behind it. At the wall centre the pedestrian goes on (crosses the road on the FAR side of the van, the side opposite to where it came from) or turns back.
At t* = t1-1 (the pedestrian is still hidden) a planner looks at the 8 forecast frames. We save the ball mass the forecast puts on the far side and on the near side, for each horizon, in units of one ball.
Three sources per event: mu* (exact forecast = the best possible planner input), the true future frames y, and the model forecast yhat. Rules, thresholds and costs are chosen later (analyze_drive.py).
cols: p, ell_cond, ell_actual, T, t1, valid, goes_on (1 = pedestrian continues, 0 = turns back), A8, F8, then far[mu*] near[mu*] far[y] near[y] far[yhat] near[yhat] (KH values each)"""
import sys, os, numpy as np, torch
from hw3 import *
from evaluate3 import CONDS, BS, msum
from hw4 import mk

@torch.no_grad()
def drive_batch(net, d):
    """One test batch d (from make) -> dict: cols (B, 6*KH) = far/near ball mass of mu*, the true frames and the forecast; good, lag, go, A8, F8 (B,); i = decision frame t* (B,); mu, P, Y (B,KH,3,S,S) = the exact forecast, the model forecast made at t* and the true frames; St = the memory state at t*.
    Shared by run_drive (the saved results) and plot/export_drive_clips.py (the driving video), so both use exactly the same masses."""
    f = net.first
    w, Rh, _ = post_hyp(d); X = d['X']; B = X.shape[0]; ar = torch.arange(B, device=dev)
    t1 = d['t1']; good = d['ok'] & (t1 - 1 >= f) & (t1 + KH - 1 <= L - 1)
    i = (t1 - 1).clamp(f, L - 1 - KH); hs = i[:, None] + torch.arange(1, KH + 1, device=dev)
    mu = torch.einsum('bk,bhkcyx->bhcyx', w[ar, :, i], Rh[ar[:, None], :, hs]); Y = X[ar[:, None], hs]
    with torch.autocast('cuda', torch.bfloat16):
        z, fs = net.enc(X.flatten(0, 1)); St = net.states(z.view(B, L, -1))
        P = net.decK(St[ar, i], [q.view(B, L, *q.shape[1:])[ar, i] for q in fs]).float()
    c, W = d['c'], d['W']; left = d['x'][ar, (d['th'] - 1).clamp(0)] < c                            # the pedestrian came from the left of the wall centre
    col = PX.view(1, S); lm = (col < (c - W / 2)[:, None]).float(); rm = (col > (c + W / 2)[:, None]).float()
    far = torch.where(left[:, None], rm, lm)[:, None, None]; near = torch.where(left[:, None], lm, rm)[:, None, None]       # (B,1,1,S)
    one = (d['vis'].sum((-1, -2)).amax(1) * .75).clamp_min(1)[:, None]                              # mass of one fully visible ball (red minus green)
    def side(Z, m): return ((Z[:, :, 0] - Z[:, :, 1]).clamp(0)[:, :, HUD:] * m).sum((2, 3)) / one
    cols = [side(Z, m) for Z in (mu, Y, P) for m in (far, near)]
    lag = torch.where(d['cue_t'] >= 0, t1 - d['cue_t'], torch.full_like(t1, -1)); go = 1 - d['b'][:, 0]
    return dict(cols=torch.cat(cols, 1), good=good, lag=lag, go=go, i=i, mu=mu, P=P, Y=Y, St=St[ar, i].float(), A8=msum(Y - mu)[:, KH - 1], F8=msum(mu - P)[:, KH - 1])

@torch.no_grad()
def run_drive(net):
    ev = []
    for pi, p in enumerate(PS):
        for ci, ell in enumerate(CONDS):
            for ch in range(12 if ell <= 16 else 40):
                d = make(BS, seed=1_000_000 * (pi + 1) + 10_000 * ci + ch, p=p, mode='test', ell=ell); r = drive_batch(net, d)
                ev.append(torch.cat([torch.stack([torch.full_like(d['T'], p, dtype=torch.float32), torch.full_like(d['T'], ell, dtype=torch.float32), r['lag'].float(),
                                                  d['T'].float(), d['t1'].float(), r['good'].float(), r['go'], r['A8'], r['F8']], 1), r['cols']], 1).cpu())
    return torch.cat(ev).numpy()

if __name__ == '__main__':
    ck = torch.load(sys.argv[1]); kind = ck.get('kind') or os.path.basename(sys.argv[1]).split('_')[0].rstrip('c')
    net = mk(kind).to(dev); net.load_state_dict(ck['sd']); net.eval(); tag = os.path.basename(sys.argv[1]).split('.')[0]
    os.makedirs('results3/drive', exist_ok=True); ev = run_drive(net); np.savez(f'results3/drive/{tag}.npz', events=ev)
    ref = f'results3/{tag}.npz'                                             # the A/F evaluation of the same checkpoint: rows must line up
    if os.path.exists(ref):
        r = np.load(ref)['events']; ok = len(r) == len(ev)
        print(tag, 'rows', len(ev), 'match A/F file:', ok, '| max |A8 diff|', np.abs(r[:, 6 + KH - 1] - ev[:, 7]).max().round(4) if ok else '-', '| max |F8 diff|', np.abs(r[:, 6 + 2 * KH - 1] - ev[:, 8]).max().round(3) if ok else '-')
    else: print(tag, 'rows', len(ev))
