"""python3 scripts/main/evaluate_rollout.py CKPT  -> results3/rollout/NAME.npz      (H3: does the GRU paint phantoms when it feeds on its own forecasts?)
The reported forecasts (evaluate3.py, evaluate_belief.py) decode frames t*+1 .. t*+8 in one shot from the state after the last true frame, so the model never sees its own output.
Here the same model is run open loop: true frames up to t* = t1-1, then every next input frame is the model's own horizon-1 forecast, 8 times (GRU only).
Same test events, same metrics as evaluate_belief.py (it calls its `metrics`), run twice on one batch: direct forecast and open-loop forecast.
events cols: p, ell_cond, ell_actual, T, t1, valid, go, then 8 metric blocks of KH for the direct forecast (tv, phantom balls, phantom fraction, forecast mass, mu* mass, true mass, success, oracle),
             the same 8 blocks for the open-loop forecast, then F[1..KH] direct and F[1..KH] open loop (sums over pixels, cue cell masked).
CPU=1 runs without a GPU (use CHUNK=20 QUICK=2 as a smoke test; QUICK saves nothing).  PYTHONPATH=src:scripts/main"""
import os, sys
if os.environ.get('CPU'):                                          # load hw.py with dev = 'cpu' (same trick as presentation/final/frames.py)
    import importlib.util, types
    _o = importlib.util.find_spec('hw').origin; _m = types.ModuleType('hw'); _m.__file__ = _o
    exec(compile(open(_o).read().replace("dev = 'cuda'", "dev = 'cpu'"), _o, 'exec'), _m.__dict__); sys.modules['hw'] = _m
import numpy as np, torch
from hw3 import *
from hw4 import mk
from evaluate3 import CONDS, BS, msum
from evaluate_drive import drive_batch
from evaluate_belief import metrics, QUICK


@torch.no_grad()
def open_loop(net, X, i):
    """X (B,L,3,S,S) true clips, i (B,) = t*. Returns (B,KH,3,S,S): frames i+1 .. i+KH, each made from the model's own previous forecast."""
    assert net.kind == 'gru', 'the open-loop rollout is written for the GRU only'
    B = X.shape[0]; ar = torch.arange(B, device=dev); out = []
    with torch.autocast('cuda', torch.bfloat16):
        z, fs = net.enc(X.flatten(0, 1))
        with torch.autocast('cuda', enabled=False): h = net.gru(z.view(B, L, -1).float())[0][ar, i][None].contiguous()      # (1,B,576): output = hidden state (one layer)
        fi = [q.view(B, L, *q.shape[1:])[ar, i] for q in fs]                                                                 # skip features of the last true frame
        for k in range(KH):
            p = net.decK(net.gn(net.proj(h[0])), fi)[:, 0].float(); out.append(p)                                           # horizon-1 forecast of the next frame
            if k < KH - 1:
                z, fi = net.enc(p)                                                                                          # ... is what the model now "sees"
                with torch.autocast('cuda', enabled=False): h = net.gru(z.float()[:, None], h)[1]
    return torch.stack(out, 1)


@torch.no_grad()
def run_rollout(net):
    ev = []
    for pi, p in enumerate(PS):
        for ci, ell in enumerate(CONDS):
            for ch in range(QUICK or (12 if ell <= 16 else 40)):
                d = make(BS, seed=1_000_000 * (pi + 1) + 10_000 * ci + ch, p=p, mode='test', ell=ell); r = drive_batch(net, d)
                r2 = dict(r, P=open_loop(net, d['X'], r['i']))
                head = torch.stack([torch.full_like(d['T'], p, dtype=torch.float32), torch.full_like(d['T'], ell, dtype=torch.float32), r['lag'].float(),
                                    d['T'].float(), d['t1'].float(), r['good'].float(), r['go']], 1)
                ev.append(torch.cat([head, metrics(d, r), metrics(d, r2), msum(r['mu'] - r['P']), msum(r['mu'] - r2['P'])], 1).cpu())
    return torch.cat(ev).numpy()


if __name__ == '__main__':
    ck = torch.load(sys.argv[1], map_location=dev); kind = ck.get('kind') or os.path.basename(sys.argv[1]).split('_')[0].rstrip('c')
    net = mk(kind).to(dev); net.load_state_dict(ck['sd']); net.eval(); tag = os.path.basename(sys.argv[1]).split('.')[0]
    ev = run_rollout(net)
    if not QUICK: os.makedirs('results3/rollout', exist_ok=True); np.savez(f'results3/rollout/{tag}.npz', events=ev)
    g = ev[(ev[:, 5] > 0) & (ev[:, 4] >= 16)]; B8 = 8 * KH
    col = lambda j, ol=0: slice(7 + ol * B8 + j * KH, 7 + ol * B8 + (j + 1) * KH); Fc = lambda ol: slice(7 + 2 * B8 + ol * KH, 7 + 2 * B8 + (ol + 1) * KH)
    print(tag, 'events', len(g))
    for p in PS:
        s = g[g[:, 0] == p]; f = lambda c: ' '.join(f'{v:6.3f}' for v in np.nanmean(s[:, c], 0))
        print(f'  p={p} n={len(s)}\n    phantom balls  direct {f(col(1))}\n    phantom balls  open   {f(col(1, 1))}\n    F (pixels)     direct {f(Fc(0))}\n    F (pixels)     open   {f(Fc(1))}')
