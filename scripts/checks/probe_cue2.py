"""python3 scripts/checks/probe_cue2.py -> stronger probe: ~1500 clips per lag, 60/20/20 train/val/test split, L2 strength chosen on the validation split. Is the cue colour decodable from the state at t*=t1-1?
For the slot model the state is also split: predicted slots / GRU hidden / attended slots."""
import os, torch
SEED = int(os.environ.get('SEED', 0))                        # SEED=1 python3 probe_cue2.py : same probe for another seed (default 0)
torch.cuda.set_per_process_memory_fraction(.25)
from hw4 import *
def probe(Fm, y):
    n = len(y); a, b = int(.6 * n), int(.8 * n); mu, sd = Fm[:a].mean(0), Fm[:a].std(0) + 1e-6; Fm = ((Fm - mu) / sd).to(dev); y = y.to(dev); best = (-1, None)
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        w = torch.zeros(Fm.shape[1], device=dev, requires_grad=True); b0 = torch.zeros(1, device=dev, requires_grad=True); opt = torch.optim.Adam([w, b0], 1e-2)
        for _ in range(300): opt.zero_grad(); (torch.nn.functional.binary_cross_entropy_with_logits(Fm[:a] @ w + b0, y[:a]) + lam * (w ** 2).sum()).backward(); opt.step()
        acc = lambda i, j: (((Fm[i:j] @ w + b0) > 0).float() == y[i:j]).float().mean().item()
        if acc(a, b) > best[0]: best = (acc(a, b), acc(0, a), acc(b, n), lam)
    return best
for kind in os.environ.get('KINDS', 'slot gru').split():
    ck = torch.load(f'ckpt3/{kind}c_s{SEED}.pt'); net = mk(kind).to(dev); net.load_state_dict(ck['sd']); net.eval()
    for ell in (2, 8, 16, 32):
        Fs, ys = [], []
        for ch in range(80):
            d = make(20, seed=8000 + ch, p=.5, mode='test', ell=ell); X = d['X']; B = 20; ar = torch.arange(B, device=dev); i = (d['t1'] - 1).clamp(0, L - 1)
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                z, fs = net.enc(X.flatten(0, 1)); St = net.states(z.view(B, L, -1))[ar, i].float()
            ok = d['ok'] & (d['cue_t'] >= 0); Fs.append(St[ok].cpu()); ys.append(d['b'].reshape(B, -1)[:, 0][ok].float().cpu())
        Fm, y = torch.cat(Fs), torch.cat(ys)
        parts = {'all': slice(None)} if not kind.startswith('slot') else {'all': slice(None), 'predicted slots': slice(0, 512), 'GRU hidden': slice(512, 2688), 'attended slots': slice(2688, 3200)}
        for nm, sl in parts.items():
            v, tr, te, lam = probe(Fm[:, sl].contiguous(), y); print(f's{SEED} {kind:5s} ell={ell:2d} {nm:15s} dim {Fm[:, sl].shape[1]:4d} n={len(y)}  val {v:.2f}  train {tr:.2f}  TEST {te:.2f}  (lam {lam})', flush=True)
    del net; torch.cuda.empty_cache()
