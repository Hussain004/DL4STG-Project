"""python3 scripts/main/evaluate_baselines.py  -> results3/copyc_s0.npz, results3/constc_s0.npz      The two reference predictors of the proposal, on the same test events as evaluate3.py (same seeds, same row order, same columns).
  copy  : every forecast frame is the last observed frame x_{t*} (the ball stays hidden behind the wall).
  const : constant-velocity extrapolation, i.e. the ball keeps its velocity through the wall (the no-turn branch; it still bounces off the box edges). At p = 0 this is mu* itself.
events cols: p, ell_cond, ell_actual, T, t1, valid, A[1..KH], F[1..KH], tot[1..KH]  (as evaluate3.py; no clips array)"""
import os, numpy as np, torch
from hw3 import *
from evaluate3 import CONDS, BS, msum

@torch.no_grad()
def run():
    out = dict(copy=[], const=[])
    for pi, p in enumerate(PS):
        for ci, ell in enumerate(CONDS):
            for ch in range(12 if ell <= 16 else 40):
                d = make(BS, seed=1_000_000 * (pi + 1) + 10_000 * ci + ch, p=p, mode='test', ell=ell)
                w, Rh, _ = post_hyp(d); X = d['X']; B = X.shape[0]; ar = torch.arange(B, device=dev)
                t1 = d['t1']; good = d['ok'] & (t1 - 1 >= 0) & (t1 + KH - 1 <= L - 1)
                i = (t1 - 1).clamp(0, L - 1 - KH); hs = i[:, None] + torch.arange(1, KH + 1, device=dev)
                mu = torch.einsum('bk,bhkcyx->bhcyx', w[ar, :, i], Rh[ar[:, None], :, hs]); Y = X[ar[:, None], hs]
                cue = d['cue_t']; lag = torch.where(cue >= 0, t1 - cue, torch.full_like(cue, -1))
                head = torch.stack([torch.full_like(d['T'], p, dtype=torch.float32), torch.full_like(d['T'], ell, dtype=torch.float32), lag.float(), d['T'].float(), t1.float(), good.float()], 1)
                for k, P in (('copy', X[ar, i][:, None].expand_as(Y)), ('const', Rh[ar[:, None], 0, hs])):         # COMB[0] = no turn at any passage
                    out[k].append(torch.cat([head, msum(Y - mu), msum(mu - P), msum(Y - P)], 1).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}

if __name__ == '__main__':
    assert COMB[0].sum() == 0
    for k, ev in run().items():
        np.savez(f'results3/{k}c_s0.npz', events=ev); g = ev[(ev[:, 5] > 0) & (ev[:, 4] >= 16)]
        for p in PS:
            s = g[g[:, 0] == p]; print(k, f'p={p} n={len(s)} A h8 {s[:, 6 + KH - 1].mean():.2f} F h8 {s[:, 6 + 2 * KH - 1].mean():.2f} | F h1..8', np.round(s[:, 6 + KH:6 + 2 * KH].mean(0), 2).tolist(), flush=True)
