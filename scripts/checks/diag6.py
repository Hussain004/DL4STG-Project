"""python3 diag6.py CKPT [p] -> diag6_NAME.npz   What does a trained net forecast at t* in the two-ball world, and how does F depend on how long each ball has been hidden?
Same test clips as evaluate6 (first 30 chunks of the chosen p). Saves per-event arrays and the frames of the first events for plotting."""
import sys, os, numpy as np, torch
from hw4 import mk
from hw6 import *
ck = torch.load(sys.argv[1]); net = mk(ck['kind']).to(dev); net.load_state_dict(ck['sd']); net.eval(); f = net.first
p = float(sys.argv[2]) if len(sys.argv) > 2 else 0.; pi = PS.index(p)
msum = lambda a: (a ** 2 * KEEP).sum((-1, -2, -3)); bm = lambda Z: ((Z[..., 0, :, :] - Z[..., 1, :, :]) / .75).clamp(0, 1).sum((-1, -2))
rows, ex = [], {k: [] for k in ('X', 'Y', 'mu', 'P')}
with torch.no_grad():
    for ch in range(30):
        d = make6(25, seed=1_000_000 * (pi + 1) + ch, p=p, mode='test'); w, Rh, _ = post_hyp6(d); X = d['X']; B = 25; ar = torch.arange(B, device=dev)
        t1 = d['t1']; good = d['ok'] & (t1 - 1 >= f) & (t1 + KH - 1 <= L - 1); i = (t1 - 1).clamp(f, L - 1 - KH); hs = i[:, None] + torch.arange(1, KH + 1, device=dev)
        mu = torch.einsum('bk,bhkcyx->bhcyx', w[ar, :, i], Rh[ar[:, None], :, hs]); Y = X[ar[:, None], hs]
        with torch.autocast('cuda', torch.bfloat16):
            z, fs = net.enc(X.flatten(0, 1)); St = net.states(z.view(B, L, -1)); fi = [q.view(B, L, *q.shape[1:])[ar, i] for q in fs]; P = net.decK(St[ar, i], fi).float()
        Fm = msum(mu - P)
        idx = torch.arange(L, device=dev)[None]; dur = []
        for k in range(2):                                              # frames since ball k was last seen
            lv = ((d['vm'][:, k] >= 1e-4) & (idx <= i[:, None])).long().mul(idx).amax(1); dur.append(i - lv)
        dur = torch.stack(dur, 1)
        rows.append(torch.stack([good.float(), Fm[:, 7], Fm[:, 0], dur.amin(1).float(), dur.amax(1).float(), d['T'].float(), d['nunres'].float(), bm(Y[:, 7]), bm(P[:, 7]), bm(mu[:, 7]), bm(Y[:, 0]), bm(P[:, 0])], 1).cpu())
        if len(ex['X']) < 3 and good.sum() >= 4:
            g = good.nonzero()[:6, 0]; ex['X'].append(X[ar, i][g].cpu()); ex['Y'].append(Y[g].cpu()); ex['mu'].append(mu[g].cpu()); ex['P'].append(P[g].cpu())
R_ = torch.cat(rows).numpy(); R_ = R_[R_[:, 0] > 0]
np.savez(f'diag6_{os.path.basename(sys.argv[1]).split(".")[0]}_p{p}.npz', rows=R_, **{k: torch.cat(v).numpy() for k, v in ex.items()})
c = ['good', 'F8', 'F1', 'dur_min', 'dur_max', 'T', 'nunres', 'mass_true8', 'mass_pred8', 'mass_mu8', 'mass_true1', 'mass_pred1']
print('n events', len(R_), ' mean F8 %.2f F1 %.2f' % (R_[:, 1].mean(), R_[:, 2].mean()), ' ball mass at h=8: true %.1f pred %.1f   h=1: true %.1f pred %.1f' % (R_[:, 7].mean(), R_[:, 8].mean(), R_[:, 10].mean(), R_[:, 11].mean()))
for a, b in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 99)):
    m = (R_[:, 4] >= a) & (R_[:, 4] < b); print(f'  longest-hidden ball hidden {a}-{b-1} frames: n={m.sum():4d}  F8 {R_[m,1].mean():6.2f}  mass true/pred {R_[m,7].mean():5.1f}/{R_[m,8].mean():5.1f}')
for nu in (1, 2): m = R_[:, 6] == nu; print(f'  nunres={nu}: n={m.sum()} F8 {R_[m,1].mean():.2f}')
