"""Self-checks for the multi-horizon posterior, weights and network. Run before training: python3 scripts/checks/test3.py"""
import time, torch
from hw3 import *

msum = lambda a: (a ** 2 * KEEP).sum((-1, -2, -3))


def mu_at(w, Rh, i, B):                                           # mu*_{i+h}, h=1..KH, at prediction time i (B,)
    ar = torch.arange(B, device=dev); hs = i[:, None] + torch.arange(1, KH + 1, device=dev)
    return torch.einsum('bk,bhkcyx->bhcyx', w[ar, :, i], Rh[ar[:, None], :, hs]), hs


# 1. p=0: mu*_{t+h} = true frame; the true branch is never rejected; weights finite and positive
for p, ell in ((0., 0), (.5, 0), (.5, 8)):
    for ch in range(4):
        d = make(50, seed=300 + ch, p=p, mode='test', ell=ell); B = 50
        w, Rh, vh = post_hyp(d); X = d['X']
        i = (d['t1'] - 1).clamp(16, L - 1 - KH); ar = torch.arange(B, device=dev)
        mu, hs = mu_at(w, Rh, i, B); Y = X[ar[:, None], hs]
        A = msum(Y - mu)
        if p == 0: assert A.max() < 1e-3, f'p=0: A_h must be 0, got {A.max().item()}'
        match = ((COMB[None] == d['b'][:, None]).all(-1)).float()          # (B,8) the true hypothesis
        assert ((w * match[..., None]).sum(1) > 0).all(), 'true hypothesis was rejected'
        tt = torch.arange(0, L - 1, device=dev); wk = weightsK(d, w, vh, tt); assert torch.isfinite(wk).all() and wk.min() >= 0 and wk.shape == (B, L - 1, KH, S, S)
print('1. ok: p=0 -> A_h=0 for every h; true hypothesis never rejected; weights finite')

# 2. A by horizon at the reappearance (p=.5 no cue vs cue 8 frames before); expect the table 0.16, 1.5, 4.4, 7.9, 11.5, 14.7, 17.0, 18.4 without cue
for p, ell in ((.5, 0), (.5, 8), (.25, 0)):
    acc, n = torch.zeros(KH, device=dev), 0
    for ch in range(8):
        d = make(50, seed=400 + ch, p=p, mode='test', ell=ell); B = 50
        w, Rh, _ = post_hyp(d); X = d['X']; ok = d['ok'] & (d['t1'] + KH - 1 <= L - 1)
        i = (d['t1'] - 1).clamp(0, L - 1 - KH); ar = torch.arange(B, device=dev)
        mu, hs = mu_at(w, Rh, i, B); A = msum(X[ar[:, None], hs] - mu)
        acc += A[ok].sum(0); n += ok.sum().item()
    print(f'2. p={p} ell={ell}: mean A_h at t1-1, h=1..{KH}:', ' '.join(f'{v:.2f}' for v in (acc / n).tolist()), f'(n={n})')

# 3. cross term of copy-last at every horizon is ~0 relative to F
for h in (1, 4, 8):
    Ft = Xt = 0.
    for ch in range(8):
        d = make(50, seed=500 + ch, p=.5, mode='test'); B = 50
        w, Rh, _ = post_hyp(d); X = d['X']
        mu = torch.einsum('bkt,bktcyx->btcyx', w[:, :, :L - h], Rh[:, :, h:]); Y = X[:, h:]; cp = X[:, :L - h]
        Ft += msum(mu - cp).sum().item(); Xt += (2 * (Y - mu) * (mu - cp) * KEEP).sum().item()
    print(f'3. h={h}: copy-last F {Ft:.0f}  cross {Xt:.1f}  ratio {Xt/Ft:.5f}')
    assert abs(Xt / Ft) < 5e-3

# 4. network smoke test, speed, memory
net = NetK('gru').to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3)
for kind in ('gru', 'tfull', 't16'):
    net = NetK(kind).to(dev)
    d = make(24, seed=1, mode='train'); tt = torch.arange(net.first, L - 1, 2, device=dev); w, Rh, vh = post_hyp(d); wk = weightsK(d, w, vh, tt)
    with torch.autocast('cuda', torch.bfloat16): l = net.loss3(d['X'], wk, tt)
    l.backward(); assert torch.isfinite(l)
    print(f'4. {kind}: loss {l.item():.4f}  core params {net.core_params()}')
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
net = NetK('gru').to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3)
for k in range(20):
    d = make(24, seed=k, mode='train'); tt = torch.arange(net.first + k % 2, L - 1, 2, device=dev); w, Rh, vh = post_hyp(d); wk = weightsK(d, w, vh, tt); del Rh, vh, w
    with torch.autocast('cuda', torch.bfloat16): l = net.loss3(d['X'], wk, tt)
    opt.zero_grad(); l.backward(); opt.step()
torch.cuda.synchronize(); print(f'5. full train step (gru): {(time.time()-t0)/20*1000:.0f} ms, peak GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GiB')
# 6. cue-free weights: identical for a clip with and without a cue (the old weights were not)
for ell in (4, 12):
    d1 = make(50, seed=900, p=.5, mode='test', ell=ell); d0 = make(50, seed=900, p=.5, mode='test', ell=0); tt = torch.arange(0, L - 1, 3, device=dev)
    w1, R1, v1 = post_hyp(d1); w0, R0, v0 = post_hyp(d0)
    new = (weightsK(d1, w1, v1, tt, alive_nc(d1, R1)) - weightsK(d0, w0, v0, tt, alive_nc(d0, R0))).abs().max().item()
    old = (weightsK(d1, w1, v1, tt) - weightsK(d0, w0, v0, tt)).abs().max().item()
    print(f'6. ell={ell}: max weight difference cued vs uncued: cue-free {new:.4f}   old (cue-informed) {old:.1f}'); assert new < 1e-4 and old > 1
print('ALL CHECKS PASSED')
