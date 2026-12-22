"""Smoke tests for the SSM and slot models: python3 scripts/checks/test4.py [ssm|slot]   (caps its own GPU memory so it can run next to a training job)"""
import sys, time, torch
torch.cuda.set_per_process_memory_fraction(.5)
from hw4 import *

kinds = sys.argv[1:] or ['ssm', 'slot']
for kind in kinds:
    net = mk(kind).to(dev); hp = net.hp
    print(f'== {kind}: core params {net.core_params():,}  total {sum(p.numel() for p in net.parameters()):,}  hp {hp}')
    # 1. causality: states up to t must not change when frames after t change
    net.eval(); B = 4; X = make(B, seed=1, mode='train')['X']; X2 = X.clone(); X2[:, 40:] = X2[:, 40:].flip(0)
    with torch.no_grad():
        z1, _ = net.enc(X.flatten(0, 1)); z2, _ = net.enc(X2.flatten(0, 1))
        s1 = net.states(z1.view(B, L, -1)); s2 = net.states(z2.view(B, L, -1))
    pre, post = (s1[:, :40] - s2[:, :40]).abs().max().item(), (s1[:, 40:] - s2[:, 40:]).abs().max().item()
    print(f'1. causality: max change before t=40: {pre:.2e} (must be ~0)   after: {post:.2e} (must be > 0)'); assert pre < 1e-4 and post > 1e-4
    # 2. loss / backward / memory / speed at the real batch size
    net.train(); opt = torch.optim.AdamW(net.parameters(), hp['lr']); torch.cuda.reset_peak_memory_stats()
    ts = []
    for k in range(12):
        d = make(24, seed=k, mode='train'); tt = torch.arange(net.first + k % hp['stride'], L - 1, hp['stride'], device=dev)
        torch.cuda.synchronize(); t0 = time.time()
        w, Rh, vh = post_hyp(d); wk = weightsK(d, w, vh, tt, alive_nc(d, Rh)); del Rh, vh, w
        with torch.autocast('cuda', torch.bfloat16): l = net.loss3(d['X'], wk, tt)
        opt.zero_grad(); l.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), hp['clip']); opt.step()
        torch.cuda.synchronize(); ts.append(time.time() - t0); assert torch.isfinite(l)
        if k in (0, 11): print(f'   step {k}: loss {l.item():.4f}  grad norm {gn.item():.3f}')
    nog = [n for n, p in net.named_parameters() if p.grad is None]
    print(f'2. step time {sum(ts[4:])/len(ts[4:])*1000:.0f} ms   peak GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GiB   params without grad: {nog[:6]}')
    # 3. evaluation path
    net.eval(); d = make(20, seed=2, p=.5, mode='test', ell=4)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        z, fs = net.enc(d['X'].flatten(0, 1)); St = net.states(z.view(20, L, -1)); P = net.decK(St[:, 20], [q.view(20, L, *q.shape[1:])[:, 20] for q in fs])
    print('3. eval decode', tuple(P.shape), 'range', P.min().item(), P.max().item()); assert P.shape == (20, KH, 3, S, S)
    del net, opt; torch.cuda.empty_cache()
print('ALL CHECKS PASSED')
