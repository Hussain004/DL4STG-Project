"""python3 scripts/main/evaluate3.py CKPT [quick]  -> results3/NAME.npz
Prediction time t* = t1-1 (last frame with no ball pixel visible before the first reappearance). For horizons h=1..KH:
  A_h = |y_{t*+h} - mu*|^2 (ambiguity)   F_h = |mu* - yhat_h|^2 (failure)   tot_h = |y - yhat|^2    (sums over pixels, cue corner masked)
events cols: p, ell_cond, ell_actual, T, t1, valid, A[1..KH], F[1..KH], tot[1..KH]     (6 + 3*KH)
clips  cols: p, A1, F1, tot1 (means over t), F1 on frames where the ball is fully visible at t and t+1"""
import sys, os, numpy as np, torch
from hw3 import *

CONDS = [0, 2, 4, 8, 12, 16, 24, 32, 48]
BS = int(os.environ.get('CHUNK', 50))                    # clips per chunk (lower it when sharing the GPU with training)
msum = lambda a: (a ** 2 * KEEP).sum((-1, -2, -3))


@torch.no_grad()
def run(net, quick=False):
    ev, cl = [], []; f = net.first
    for pi, p in enumerate(PS):
        for ci, ell in enumerate(CONDS):
            nch = (2 if quick else (12 if ell <= 16 else 40))
            for ch in range(nch):
                d = make(BS, seed=1_000_000 * (pi + 1) + 10_000 * ci + ch, p=p, mode='test', ell=ell)
                w, Rh, _ = post_hyp(d); X = d['X']; B = X.shape[0]; ar = torch.arange(B, device=dev)
                t1 = d['t1']; good = d['ok'] & (t1 - 1 >= f) & (t1 + KH - 1 <= L - 1)
                i = (t1 - 1).clamp(f, L - 1 - KH); hs = i[:, None] + torch.arange(1, KH + 1, device=dev)          # (B,KH)
                mu = torch.einsum('bk,bhkcyx->bhcyx', w[ar, :, i], Rh[ar[:, None], :, hs])                      # (B,KH,3,S,S)
                Y = X[ar[:, None], hs]
                with torch.autocast('cuda', torch.bfloat16):
                    z, fs = net.enc(X.flatten(0, 1)); Z = z.view(B, L, -1); St = net.states(Z)
                    fi = [q.view(B, L, *q.shape[1:])[ar, i] for q in fs]
                    P = net.decK(St[ar, i], fi).float()
                    fa = [q.view(B, L, *q.shape[1:])[:, f:L - 1].flatten(0, 1) for q in fs]                       # clip-level, horizon 1
                    P1 = net.decK(St[:, f:L - 1].flatten(0, 1), fa).view(B, L - 1 - f, KH, 3, S, S)[:, :, 0].float()
                A, Fm, tot = msum(Y - mu), msum(mu - P), msum(Y - P)                                              # (B,KH)
                cue = d['cue_t']; lag = torch.where(cue >= 0, t1 - cue, torch.full_like(cue, -1))
                ev.append(torch.cat([torch.stack([torch.full_like(d['T'], p, dtype=torch.float32), torch.full_like(d['T'], ell, dtype=torch.float32),
                                                  lag.float(), d['T'].float(), t1.float(), good.float()], 1), A, Fm, tot], 1).cpu())
                mu1 = torch.einsum('bkt,bktcyx->btcyx', w[..., :-1], Rh[:, :, 1:])
                Yn = X[:, 1:]; A1 = msum(Yn[:, f:] - mu1[:, f:]); F1 = msum(mu1[:, f:] - P1); T1 = msum(Yn[:, f:] - P1)
                mass = d['vis'].sum((-1, -2)); vv = (mass[:, f:L - 1] >= .5) & (mass[:, f + 1:] >= .5)
                cl.append(torch.stack([torch.full_like(d['T'], p, dtype=torch.float32), A1.mean(1), F1.mean(1), T1.mean(1),
                                       (F1 * vv).sum(1) / vv.sum(1).clamp_min(1)], 1).cpu())
    return torch.cat(ev).numpy(), torch.cat(cl).numpy()


if __name__ == '__main__':
    ck = torch.load(sys.argv[1]); kind = ck.get('kind') or os.path.basename(sys.argv[1]).split('_')[0]
    net = NetK(kind).to(dev); net.load_state_dict(ck['sd']); net.eval()
    tag = os.path.basename(sys.argv[1]).split('.')[0] + ('_quick' if len(sys.argv) > 2 else ''); os.makedirs('results3', exist_ok=True)
    ev, cl = run(net, quick=len(sys.argv) > 2)
    np.savez(f'results3/{tag}.npz', events=ev, clips=cl)
    g = ev[(ev[:, 5] > 0) & (ev[:, 4] >= 16)]
    print(tag, 'events', len(g), '| F on visible frames (h=1)', cl[:, 4].mean().round(4))
    for p in PS:
        s = g[g[:, 0] == p]; fmt = lambda c: ' '.join(f'{v:6.2f}' for v in s[:, c:c + KH].mean(0))
        print(f'  p={p} n={len(s)}\n    A  h=1..{KH}: {fmt(6)}\n    F  h=1..{KH}: {fmt(6 + KH)}\n    tot      : {fmt(6 + 2 * KH)}')
