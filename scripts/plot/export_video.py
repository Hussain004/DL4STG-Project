"""python3 scripts/plot/export_video.py -> video_data.npz. Picks test clips and stores, per clip, the true frames, the exact posterior forecasts mu*_{t+h}
and every model's forecast of frame t+h made after frame t (h=1..8), plus A / F / tot per (t,h) and the world state for a vector re-render."""
import os, numpy as np, torch
from hw4 import *

SEEDK = int(os.environ.get('SEEDK', 0))
KINDS = ['gru', 'ssm', 'tfull', 't16', 't8', 'slot']
# name, p, cue lag, minimum hiding time, window for t1, wanted first-passage branch (1 = turns back)
SEL = [('A', .5, 0, 22, (30, 52), 1), ('B', .5, 16, 22, (36, 52), 0), ('C', 0., 0, 22, (30, 52), 0)]


def pick(p, ell, Tmin, t1w, turn, tries=60):
    for i in range(tries):
        d = make(300, seed=424_242 + 97 * i, p=p, mode='test', ell=ell)
        m = d['ok'] & (d['T'] >= Tmin) & (d['t1'] >= t1w[0]) & (d['t1'] <= t1w[1]) & (d['t1'] + KH - 1 <= L - 1) & (d['b'][:, 0] == turn) & (d['ncross'] <= 2)
        if ell: m &= d['cue_t'] >= 1
        idx = m.nonzero().flatten()
        if len(idx):
            j = int(idx[0]); return {k: (v[j:j + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 300 else v) for k, v in d.items()}
    raise SystemExit('no clip for ' + str((p, ell)))


msum = lambda a: (a ** 2 * KEEP).sum((-1, -2, -3))
u8 = lambda a: (a.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
nets = {}
for k in KINDS:
    ck = torch.load(f'ckpt3/{k}c_s{SEEDK}.pt'); n = mk(k).to(dev); n.load_state_dict(ck['sd']); n.eval(); nets[k] = n
out = {}
for name, p, ell, Tmin, t1w, turn in SEL:
    d = pick(p, ell, Tmin, t1w, float(turn)); X = d['X']                                       # (1,L,3,S,S)
    w, Rh, _ = post_hyp(d)                                                                      # w (1,8,L), Rh (1,8,L,3,S,S)
    MU = torch.zeros(L, KH, 3, S, S, device=dev); Y = torch.zeros(L, KH, 3, S, S, device=dev)
    for h in range(1, KH + 1):
        for t in range(L - h):
            MU[t, h - 1] = torch.einsum('k,kcyx->cyx', w[0, :, t], Rh[0, :, t + h]); Y[t, h - 1] = X[0, t + h]
    ok = (torch.arange(L, device=dev)[:, None] + torch.arange(1, KH + 1, device=dev)[None] <= L - 1).float()          # (L,KH)
    pre = f'{name}_'; out[pre + 'X'] = u8(X[0]); out[pre + 'MU'] = u8(MU); out[pre + 'ok'] = ok.cpu().numpy()
    out[pre + 'A'] = (msum(Y - MU) * ok).cpu().numpy()
    for k in KINDS:
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            z, fs = nets[k].enc(X.flatten(0, 1)); St = nets[k].states(z.view(1, L, -1))
            P = nets[k].decK(St.flatten(0, 1), fs).float()                                      # (L,KH,3,S,S)
        out[pre + 'P_' + k] = u8(P); out[pre + 'F_' + k] = (msum(MU - P) * ok).cpu().numpy(); out[pre + 'T_' + k] = (msum(Y - P) * ok).cpu().numpy()
    xh, _ = traj(d['xs'], d['vx'], d['c'], COMB[None])                                          # (1,8,L) ball x of every branch hypothesis
    out[pre + 'xh'] = xh[0].cpu().numpy(); out[pre + 'w'] = w[0].cpu().numpy(); out[pre + 'x'] = d['x'][0].cpu().numpy(); out[pre + 'y'] = d['Y'][0].cpu().numpy()
    out[pre + 'meta'] = np.array([float(d['p'][0]), float(d['c'][0]), float(d['W'][0]), float(d['th'][0]), float(d['t1'][0]), float(d['T'][0]),
                                  float(d['cue_t'][0]), float(d['b'][0, 0]), float(d['ncross'][0]), float(d['b'][0, 1]), float(d['b'][0, 2])])
    print(name, 'p', float(d['p'][0]), 'c', float(d['c'][0]), 'W', float(d['W'][0]), 'th', int(d['th'][0]), 't1', int(d['t1'][0]), 'T', int(d['T'][0]), 'cue_t', int(d['cue_t'][0]), 'b', d['b'][0].tolist(), 'ncross', int(d['ncross'][0]), flush=True)
    ts = int(d['t1'][0]) - 1
    print('  F at t*, h=8:', {k: round(float(out[pre + 'F_' + k][ts, 7]), 2) for k in KINDS}, ' A', round(float(out[pre + 'A'][ts, 7]), 2), flush=True)
np.savez_compressed(f'video_data_s{SEEDK}.npz', **out); print('saved', f'video_data_s{SEEDK}.npz', {k: v.shape for k, v in list(out.items())[:3]})
