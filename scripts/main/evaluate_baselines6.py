"""python3 scripts/main/evaluate_baselines6.py -> results6/copy2_s0.npz, results6/const2_s0.npz   Two-ball version of evaluate_baselines.py (same test clips, row order and columns as evaluate6.py).
  copy  : every forecast frame is the last observed frame x_{t*} (both balls stay hidden behind the wall).
  const : the no-turn hypothesis (COMB6[0]): both balls keep their velocity through the wall, with the TRUE start states. At p = 0 this is mu* itself."""
import numpy as np, torch
from hw6 import *
from evaluate6 import BS, NCH, msum

@torch.no_grad()
def run():
    out = dict(copy=[], const=[])
    for pi, p in enumerate(PS):
        for ch in range(NCH):
            d = make6(BS, seed=1_000_000 * (pi + 1) + ch, p=p, mode='test')
            w, Rh, _ = post_hyp6(d); X = d['X']; B = X.shape[0]; ar = torch.arange(B, device=dev)
            t1 = d['t1']; good = d['ok'] & (t1 - 1 >= 0) & (t1 + KH - 1 <= L - 1)
            i = (t1 - 1).clamp(0, L - 1 - KH); hs = i[:, None] + torch.arange(1, KH + 1, device=dev)
            mu = torch.einsum('bk,bhkcyx->bhcyx', w[ar, :, i], Rh[ar[:, None], :, hs]); Y = X[ar[:, None], hs]
            z0 = torch.zeros_like(d['T'], dtype=torch.float32)
            head = torch.stack([z0 + p, z0, z0 - 1, d['T'].float(), t1.float(), good.float()], 1)
            for k, P in (('copy', X[ar, i][:, None].expand_as(Y)), ('const', Rh[ar[:, None], 0, hs])):
                out[k].append(torch.cat([head, msum(Y - mu), msum(mu - P), msum(Y - P), d['nunres'][:, None].float()], 1).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}

if __name__ == '__main__':
    assert COMB6[0].sum() == 0
    import os; os.makedirs('results6', exist_ok=True)
    for k, ev in run().items():
        np.savez(f'results6/{k}2_s0.npz', events=ev); g = ev[(ev[:, 5] > 0) & (ev[:, 4] >= 16)]
        for p in PS:
            s = g[g[:, 0] == p]; print(k, f'p={p} n={len(s)} A h8 {s[:, 6 + KH - 1].mean():.2f} F h8 {s[:, 6 + 2 * KH - 1].mean():.2f} | F h1..8', np.round(s[:, 6 + KH:6 + 2 * KH].mean(0), 2).tolist(), flush=True)
