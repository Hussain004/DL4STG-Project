"""Self-checks for the two-ball world. Run before training: python3 scripts/checks/test6.py [quick]
 (i)   p=0: A_h = 0 at every horizon and the true hypothesis is never rejected (also: every ball is visible >= 3 frames, weights finite)
 (ii)  cross term of the copy-last predictor is ~0 relative to F at h = 1, 4, 8
 (iii) label swap: swapping every latent of ball 0 and ball 1 gives identical frames, mu*, loss weights and event selection
 (iv)  step time and memory of GRU / SSM / Slot with 16 hypotheses; yield of valid events"""
import sys, time, torch
from hw4 import mk
from hw6 import *

QUICK = len(sys.argv) > 1
msum = lambda a: (a ** 2 * KEEP).sum((-1, -2, -3))
NCH = 2 if QUICK else 8


def mu_at(w, Rh, i, B):
    ar = torch.arange(B, device=dev); hs = i[:, None] + torch.arange(1, KH + 1, device=dev)
    return torch.einsum('bk,bhkcyx->bhcyx', w[ar, :, i], Rh[ar[:, None], :, hs]), hs


# yield + (i)
for p in (0., .25, .5):
    n = nok = ncon = n1 = n2 = 0; Ts = []
    for ch in range(NCH):
        B = 25; d = make6(B, seed=300 + ch, p=p, mode='test'); w, Rh, vh = post_hyp6(d); X = d['X']
        hd = d['vm'] < 1e-4; fh = torch.where(hd.any(2), hd.float().argmax(2), torch.full_like(hd.float().argmax(2), L)); assert (fh >= 3).all(), f'a ball hid at frame {fh.min().item()}'
        i = (d['t1'] - 1).clamp(16, L - 1 - KH); ar = torch.arange(B, device=dev)
        mu, hs = mu_at(w, Rh, i, B); A = msum(X[ar[:, None], hs] - mu)
        ok = d['ok'] & (d['t1'] + KH - 1 <= L - 1) & (d['t1'] - 1 >= 16)
        if p == 0: assert A[ok].max() < 1e-3, f'p=0: A_h must be 0, got {A[ok].max().item()}'
        match = (COMB6[None] == d['b'][:, None]).all(-1).float()
        assert ((w * match[..., None]).sum(1) > 0).all(), 'true hypothesis was rejected'
        tt = torch.arange(0, L - 1, device=dev); wk = weightsK6(d, w, vh, tt); assert torch.isfinite(wk).all() and wk.min() >= 0 and wk.shape == (B, L - 1, KH, S, S)
        n += B; nok += ok.sum().item(); n1 += (d['nunres'][ok] == 1).sum().item(); n2 += (d['nunres'][ok] == 2).sum().item(); Ts += d['T'][ok].tolist()
    print(f'(i) p={p}: valid events {nok}/{n} clips ({100*nok/max(n,1):.0f}%)  one unobserved passage {n1}, two {n2}  median T {sorted(Ts)[len(Ts)//2] if Ts else -1}')
print('(i) ok: A_h=0 at p=0, true hypothesis never rejected, every ball visible >= 3 frames, weights finite')
for p in (.25, .5):
    acc, n = torch.zeros(KH, device=dev), 0
    for ch in range(NCH):
        B = 25; d = make6(B, seed=400 + ch, p=p, mode='test'); w, Rh, _ = post_hyp6(d); X = d['X']; ok = d['ok'] & (d['t1'] + KH - 1 <= L - 1) & (d['t1'] - 1 >= 16)
        i = (d['t1'] - 1).clamp(0, L - 1 - KH); ar = torch.arange(B, device=dev); mu, hs = mu_at(w, Rh, i, B); A = msum(X[ar[:, None], hs] - mu)
        acc += A[ok].sum(0); n += ok.sum().item()
    print(f'    p={p}: mean A_h at t1-1, h=1..{KH}:', ' '.join(f'{v:.2f}' for v in (acc / max(n, 1)).tolist()), f'(n={n})')

# (ii)
for h in (1, 4, 8):
    Ft = Xt = 0.
    for ch in range(NCH):
        d = make6(25, seed=500 + ch, p=.5, mode='test'); w, Rh, _ = post_hyp6(d); X = d['X']
        mu = torch.einsum('bkt,bktcyx->btcyx', w[:, :, :L - h], Rh[:, :, h:]); Y = X[:, h:]; cp = X[:, :L - h]
        Ft += msum(mu - cp).sum().item(); Xt += (2 * (Y - mu) * (mu - cp) * KEEP).sum().item()
    print(f'(ii) h={h}: copy-last F {Ft:.0f}  cross {Xt:.1f}  ratio {Xt/Ft:.5f}'); assert abs(Xt / Ft) < 5e-3
print('(ii) ok')

# (iii) label swap
for p in (.25, .5):
    d = make6(25, seed=600, p=p, mode='test'); sw = {k: v for k, v in d.items() if k in ('W', 'c', 'p', 'g')}
    for a in ('xs', 'vx', 'ys', 'vy'): sw[a + '0'], sw[a + '1'] = d[a + '1'], d[a + '0']
    sw['b'] = torch.cat([d['b'][:, NB2:], d['b'][:, :NB2]], 1)
    e = make6(25, seed=600, p=p, mode='test', dd=sw)
    assert torch.equal(d['X'], e['X']), 'frames differ after the label swap'
    for k in ('ok', 'th', 't1', 'T', 'nunres', 'contact_t'): assert torch.equal(d[k], e[k]), k
    w1, R1, v1 = post_hyp6(d); w2, R2, v2 = post_hyp6(e); B = 25
    i = (d['t1'] - 1).clamp(0, L - 1 - KH); m1, _ = mu_at(w1, R1, i, B); m2, _ = mu_at(w2, R2, i, B)
    tt = torch.arange(0, L - 1, 2, device=dev); k1, k2 = weightsK6(d, w1, v1, tt), weightsK6(e, w2, v2, tt)
    print(f'(iii) p={p}: frames identical, event selection identical; max |mu*_a - mu*_b| {(m1-m2).abs().max().item():.1e}, max |weights_a - weights_b| {(k1-k2).abs().max().item():.1e}')
    assert (m1 - m2).abs().max() < 1e-5 and (k1 - k2).abs().max() < 1e-4
print('(iii) ok')

# (iv) speed and memory
if not QUICK:
    for kind in ('gru', 'ssm', 'slot'):
        net = mk(kind).to(dev); hp = getattr(net, 'hp', dict(lr=1e-3, warm=300, clip=1., stride=2)); opt = torch.optim.AdamW(net.parameters(), hp['lr']); torch.cuda.reset_peak_memory_stats(); ts = []
        for k in range(12):
            d = make6(24, seed=k, mode='train'); tt = torch.arange(net.first + k % hp['stride'], L - 1, hp['stride'], device=dev)
            torch.cuda.synchronize(); t0 = time.time()
            w, Rh, vh = post_hyp6(d); wk = weightsK6(d, w, vh, tt); del Rh, vh, w
            with torch.autocast('cuda', torch.bfloat16): l = net.loss3(d['X'], wk, tt)
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), hp['clip']); opt.step()
            torch.cuda.synchronize(); ts.append(time.time() - t0); assert torch.isfinite(l)
        print(f'(iv) {kind}: step {sum(ts[4:])/len(ts[4:])*1000:.0f} ms, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB, loss {l.item():.4f}')
        del net, opt; torch.cuda.empty_cache()
print('ALL CHECKS PASSED')
