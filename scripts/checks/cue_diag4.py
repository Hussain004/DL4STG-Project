"""Which side does each model paint the ball on at h=8, predicted from t1-1? q = predicted ball mass on the TRUE side / mass on both sides."""
import os, sys, torch
from hw4 import *
SEED = int(os.environ.get('SEED', 0))                        # SEED=1 python3 cue_diag4.py : same check for another seed (default 0)
def side_mass(fr, c, W):                                     # fr (B,3,S,S) -> (left, right) ball-coloured mass, wall excluded
    bm = (fr[:, 0] - fr[:, 1]).clamp(0)[:, HUD:]            # red minus green: ball .75, background/wall 0
    col = PX.view(1, S); lm = (col < (c - W / 2)[:, None]).float(); rm = (col > (c + W / 2)[:, None]).float()
    return (bm * lm[:, None]).sum((1, 2)), (bm * rm[:, None]).sum((1, 2))
for kind in os.environ.get('KINDS', 'slot ssm gru').split():
    ck = torch.load(f'ckpt3/{kind}c_s{SEED}.pt'); net = mk(kind).to(dev); net.load_state_dict(ck['sd']); net.eval(); f = net.first
    out = []
    for ell in (0, 2, 8, 32):
        qs, flips = [], []
        for ch in range(6):
            d = make(50, seed=5000 + ch, p=.5, mode='test', ell=ell); X = d['X']; B = 50; ar = torch.arange(B, device=dev)
            ok = d['ok'] & (d['t1'] - 1 >= f) & (d['t1'] + KH - 1 <= L - 1); i = (d['t1'] - 1).clamp(f, L - 1 - KH)
            def pred(Xin):
                with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                    z, fs = net.enc(Xin.flatten(0, 1)); St = net.states(z.view(B, L, -1))
                    return net.decK(St[ar, i], [q.view(B, L, *q.shape[1:])[ar, i] for q in fs]).float()[:, KH - 1]
            P = pred(X); Y = X[ar, i + KH]
            lt, rt = side_mass(Y, d['c'], d['W']); lp, rp = side_mass(P, d['c'], d['W'])
            tl = lt > rt; q = torch.where(tl, lp, rp) / (lp + rp).clamp_min(1e-6)
            qs.append(q[ok & (lt + rt > 5)])
            if ell:                                        # counterfactual: flip the colour of the cue frame
                Xf = X.clone(); cc = d['cue_t'].clamp(min=0); has = d['cue_t'] >= 0
                cell = Xf[ar, cc][:, :, :HUD, :HUD]; sw = torch.where(cell[:, 0:1].mean((2, 3), keepdim=True) > .6, BLU.view(1, 3, 1, 1), YEL.view(1, 3, 1, 1)); sw = torch.where(cell[:, 2:3].mean((2,3), keepdim=True) > .4, YEL.view(1,3,1,1), BLU.view(1,3,1,1)) if False else None
        out.append((ell, torch.cat(qs)))
    print(f's{SEED}', kind, ' | '.join(f'ell={e}: mean q {q.mean():.2f}, q>.5 {(q > .5).float().mean():.2f}, q<.2 {(q < .2).float().mean():.2f}, q>.8 {(q > .8).float().mean():.2f} (n={len(q)})' for e, q in out))
