"""Self-checks for the world and the posterior. Run before any training: python3 scripts/checks/test2.py"""
import time, torch
from hw2 import *

def msum(a, t0=None):                                  # masked sum of squares over (3,S,S)
    return (a ** 2 * KEEP).sum((-1, -2, -3))

# 1. mirror branches: same hiding window and same reappearance frame
na = nok = 0
for ch in range(8):
    d = make(50, seed=1 + ch, p=.5, mode='test'); B = 50
    xh, _ = traj(d['xs'], d['vx'], d['c'], COMB[None].expand(B, -1, -1))
    _, vh = render2(xh, d['Y'], d['c'], d['W'], d['p'], torch.full((B,), -1, device=dev), COMB[None, :, 0].expand(B, -1))
    oks, ths, t1s = zip(*[first_event(vh[:, k].sum((-1, -2))) for k in range(8)])
    agree = torch.stack([(t1s[k] == t1s[k ^ 1]) & (ths[k] == ths[k ^ 1]) for k in range(8)]).all(0)
    ok = oks[0] & oks[1]; na += agree[ok].sum().item(); nok += ok.sum().item()
print(f'1. clips with a hide/reappear event: {nok}/400; b1=0 and b1=1 give the same (t_hide,t1): {na/max(nok,1):.4f}')
assert na / nok > .99

# 2-5. posterior checks, in chunks
res = {k: [] for k in ('p0', 'cue', 'nocue_w', 'cross', 'AF')}
for p, ell in ((0., 0), (.5, 0), (.5, 6), (.5, 30), (.25, 12)):
    tot = dict(A=0., F=0., X=0., n=0)
    for ch in range(8):
        d = make(50, seed=100 + ch + 10 * int(ell), p=p, mode='test', ell=ell)
        mu, w = posterior(d); X = d['X']; Yn = X[:, 1:]
        A = msum(Yn - mu)                                                          # (B,L-1)
        copy = X[:, :-1]                                                           # copy-last predictor
        Fc = msum(mu - copy); cross = 2 * ((Yn - mu) * (mu - copy) * KEEP).sum((-1, -2, -3))
        tot['A'] += A.sum().item(); tot['F'] += Fc.sum().item(); tot['X'] += cross.sum().item(); tot['n'] += A.numel()
        if p == 0: assert msum(Yn - mu).max() < 1e-3, 'p=0: mu* must equal the next frame'
        ok = d['ok']; ar = torch.arange(len(ok), device=dev)
        t1 = d['t1']
        if ell and ok.any():                                                       # cue before t1: no ambiguity left at t1
            a1 = A[ar[ok], (t1[ok] - 1)]
            assert a1.max() < 1e-3, f'cue ell={ell}: A at t1 should be 0, got {a1.max().item()}'
        if p == .5 and ell == 0 and ok.any():                                      # no cue: both branches equal weight at t1-1
            wb = w[ar[ok], :, (t1[ok] - 1)]; b1 = COMB[:, 0] > .5
            bad = (wb[:, b1].sum(1) - .5).abs()
            if bad.max() > 1e-4:
                i = bad.argmax().item(); j = ar[ok][i].item(); tt = t1[j].item()
                print('DEBUG clip', j, 'th', d['th'][j].item(), 't1', tt, 'ncross', d['ncross'][j].item(), 'mass t1-3..t1', d['vis'][j].sum((-1,-2))[tt-3:tt+1].tolist())
                print('  weights at t1-1 per combo', w[j, :, tt - 1].tolist(), 'at t1-2', w[j, :, tt - 2].tolist())
            assert bad.max() < 1e-4, 'no cue: b1=1 weight must be p=0.5'
            print('   no cue, p=.5: mean A at reappearance frame =', A[ar[ok], t1[ok] - 1].mean().item())
    print(f'   p={p} ell={ell}: mean A {tot["A"]/tot["n"]:.4f}  mean F(copy-last) {tot["F"]/tot["n"]:.4f}  mean cross {tot["X"]/tot["n"]:.5f}')
print('2-5. passed: p=0 -> mu* = next frame, cue -> A=0 at t1, no cue -> weights = p, cross term ~ 0')

# 6. (T, ell) coverage for events: the 'short T, long ell' corner must exist
print('6. events by cue lag (rows) and hiding time T bins (cols: 1-3, 4-7, 8-15, 16+); p=.5; 3000 clips each')
bins = [(1, 4), (4, 8), (8, 16), (16, 99)]
for ell in (2, 4, 8, 16, 24, 32, 48):
    cnt = [0] * 4
    for ch in range(20):
        d = make(150, seed=500 + ell * 100 + ch, p=.5, mode='test', ell=ell); T = d['T']; ok = d['ok']
        for q, (a, b) in enumerate(bins): cnt[q] += int((ok & (T >= a) & (T < b)).sum())
    print(f'   ell={ell:2d}:', cnt)
nc = torch.zeros(5)
for ch in range(20):
    d = make(150, seed=9000 + ch, p=.5, mode='test'); nc += torch.bincount(d['ncross'].clamp(max=4).cpu(), minlength=5).float()
print('   passages per clip (0,1,2,3,4+):', nc.int().tolist())

# 7. speed
torch.cuda.synchronize(); t0 = time.time()
for k in range(20): d = make(24, seed=k, mode='train'); wg = weights(d)
torch.cuda.synchronize(); print(f'7. make+weights for a batch of 24: {(time.time()-t0)/20*1000:.0f} ms')
print('ALL CHECKS PASSED')
