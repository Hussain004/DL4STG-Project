"""Multi-horizon version of hw2. After frame t every model predicts frames t+1 .. t+KH (one decoder, KH*3 output channels).
Only the last decoder layer is wider; encoder, memory core and decoder body are identical to hw2.
Target for horizon h: mu*_{t+h} = E[y_{t+h} | x_{<=t}] = sum_b w_b(t) R_b(t+h)  (exact, same enumeration as hw2)."""
import torch, torch.nn as nn
from hw2 import *

KH = 8


class NetK(Net2):
    def __init__(s, kind, D=256):
        super().__init__(kind, D)
        s.d[3] = nn.ConvTranspose2d(64, 3 * KH, 4, 2, 1)

    def dec(s, state, fs):                                  # same as Net.dec, but the last layer + sigmoid run in fp32 (bf16 output rounding ~ the old noise floor)
        h = torch.cat([s.dfc(state).view(-1, 256, 4, 4), fs[3]], 1)
        h = torch.cat([s.d[0](h), fs[2]], 1); h = torch.cat([s.d[1](h), fs[1]], 1); h = torch.cat([s.d[2](h), fs[0]], 1)
        with torch.autocast('cuda', enabled=False): return torch.sigmoid(s.d[3](h.float()))

    def decK(s, state, fs):                                  # -> (N, KH, 3, S, S)
        return s.dec(state, fs).view(-1, KH, 3, S, S)

    def loss3(s, X, wk, tt):
        """tt (nt,): prediction times used in this step (>= first). wk (B,nt,KH,S,S): weight for predicting frame t+h from frames <= t.
        Targets (t,h) and (t+1,h-1) are the same frame, so using every second t keeps almost all the signal."""
        B, Lh = X.shape[:2]
        z, fs = s.enc(X.flatten(0, 1)); Z = z.view(B, Lh, -1)
        fs = [q.view(B, Lh, *q.shape[1:])[:, tt].flatten(0, 1) for q in fs]
        P = s.decK(s.states(Z)[:, tt].flatten(0, 1), fs).view(B, len(tt), KH, 3, S, S)
        tot = 0.
        for h in range(1, KH + 1):
            m = tt + h <= Lh - 1                             # target frame t+h exists
            tot = tot + (wk[:, m, h - 1].unsqueeze(2) * (P[:, m, h - 1].float() - X[:, tt[m] + h]) ** 2).mean()
        return tot / KH


@torch.no_grad()
def post_hyp(d):
    """w (B,8,L): posterior weight of every branch hypothesis after seeing frames <= t. Rh frames, vh visible-ball coverage per hypothesis."""
    B = d['X'].shape[0]; b = COMB[None].expand(B, -1, -1)
    xh, _ = traj(d['xs'], d['vx'], d['c'], b)
    Rh, vh = render2(xh, d['Y'], d['c'], d['W'], d['p'], d['cue_t'], b[..., 0])
    cons = ((Rh - d['X'][:, None]).abs().amax((-1, -2, -3)) < 5e-4).float().cummin(-1).values
    pr = torch.where(b > .5, d['p'][:, None, None], 1 - d['p'][:, None, None]).prod(-1)
    w = cons * pr[..., None]; w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
    return w, Rh, vh


@torch.no_grad()
def alive_nc(d, Rh):
    """Hypotheses still possible after frames <= t, IGNORING the cue cell. A weight built from this is the same for a clip with and without a cue.
    (Weights built from the cue-informed posterior made a cue-blind model paint a full-intensity ball on both sides: w=61 on the true side, 1 on the other.)"""
    B = Rh.shape[0]
    cons = (((Rh - d['X'][:, None]).abs() * KEEP).amax((-1, -2, -3)) < 5e-4).float().cummin(-1).values       # (B,8,L)
    pr = torch.where(COMB[None] > .5, d['p'][:, None, None], 1 - d['p'][:, None, None]).prod(-1)           # (B,8)
    return cons * (pr > 0).float()[..., None]


@torch.no_grad()
def weightsK(d, w, vh, tt, alive=None):
    """Weight 1 everywhere, +20 near where ANY still-possible hypothesis shows the ball at t+h, +40 more of that if the ball is hidden now
    (it was seen before). Everything is a function of frames <= t (through w), so the optimum stays mu*_{t+h}. Cue corner masked.
    Returns (B,len(tt),KH,S,S); entries whose target frame t+h does not exist stay 0."""
    B = vh.shape[0]
    v = d['vis'].sum((-1, -2)) >= .5
    hid = (torch.cummax(v.float(), 1).values.bool() & ~v).float()                     # (B,L)
    alive = (w > 0).float() if alive is None else alive
    out = torch.zeros(B, len(tt), KH, S, S, device=dev)
    for h in range(1, KH + 1):
        m = tt + h <= L - 1; ti = tt[m]
        fg = (alive[:, :, ti, None, None] * vh[:, :, ti + h]).amax(1)                # (B,nm,S,S)
        fg = nn.functional.max_pool2d(fg.flatten(0, 1)[:, None], 7, 1, 3).view(B, len(ti), S, S)
        out[:, m, h - 1] = 1 + 20 * fg + 40 * fg * hid[:, ti, None, None]
    return out * KEEP
