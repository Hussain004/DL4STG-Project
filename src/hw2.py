"""Hiding world v2: ambiguity dial p, cue light, exact posterior. One ball, up to NB wall passages.

World. A ball moves in a box. A full-height wall hides it. Each time the ball reaches the wall centre line c, it
either continues (prob 1-p) or turns back (prob p). The turned ball is the MIRROR IMAGE of the continuing ball
about c, so both branches hide it for the same time T and only the reappearance side differs (2c is an integer).
HUD (top rows 0..HUD-1): p-dial bar (so one model serves all p) and a one-frame cue light (yellow = continue,
blue = turn) that shows the branch of the FIRST passage. The ball never enters the HUD band.
Posterior. Hypothesis = branch vector b in {0,1}^NB. Render each hypothesis, keep the ones that match every
observed frame, weight by the prior, average the next-frame renders -> mu*."""
import torch, torch.nn as nn
from hw import Net, S, R, L, BG, strip_cov, PX, dev          # pilot encoder/decoder/memory cores, unchanged

HUD, NB, PS = 6, 3, (0., .25, .5)
BALL = torch.tensor([1., .25, .25], device=dev); WALL = torch.tensor([.55, .55, .58], device=dev)
DIAL = torch.tensor([.8, .8, .8], device=dev)
YEL = torch.tensor([1., .85, 0.], device=dev); BLU = torch.tensor([.2, .5, 1.], device=dev)
COMB = torch.tensor([[(i >> k) & 1 for k in range(NB)] for i in range(2 ** NB)], device=dev, dtype=torch.float32)
IY = torch.arange(S, device=dev)
CUEMASK = ((IY.view(S, 1) < HUD) & (IY.view(1, S) < HUD))                  # (S,S) cue light cell
KEEP = (~CUEMASK).float()                                                  # loss / metric mask: cue onset is not predictable


def fold(u, lo, hi):                                                       # reflect an unfolded coordinate into [lo,hi]
    Lr = hi - lo; w = (u - lo) % (2 * Lr)
    return lo + torch.where(w > Lr, 2 * Lr - w, w)


def sample(B, p, seed, wr=(10., 40.)):
    g = torch.Generator(device=dev); g.manual_seed(seed)
    U = lambda *s: torch.rand(*s, device=dev, generator=g)
    W = wr[0] + (wr[1] - wr[0]) * U(B)
    c = torch.round(2 * (32 + 8 * (U(B) - .5))) / 2                        # 2c integer -> mirror maps pixels to pixels
    x0, x1 = c - W / 2, c + W / 2
    left = U(B) < .5
    lo = torch.where(left, torch.full_like(c, R), torch.clamp(x1 + R + 3, max=S - R))
    hi = torch.where(left, torch.clamp(x0 - R - 3, min=R), torch.full_like(c, S - R))
    xs = lo + (hi - lo) * U(B)
    sp = .5 + 1.1 * U(B)
    toward = U(B) < .5
    vx = sp * torch.where(left, 1., -1.) * torch.where(toward, 1., -1.)
    ys = HUD + R + (S - R - HUD - R) * U(B); vy = 1.6 * (U(B) - .5)
    pv = p if torch.is_tensor(p) else torch.full((B,), float(p), device=dev)
    b = (U(B, NB) < pv[:, None]).float()
    return dict(W=W, c=c, xs=xs, vx=vx, ys=ys, vy=vy, p=pv, b=b, g=g)


def traj(xs, vx, c, b):
    """xs,vx,c (B,), b (B,K,NB) -> x (B,K,L). Crossing c for the k-th time: turn (mirror about c, reverse) if b[k]=1."""
    B, K, _ = b.shape
    x = xs[:, None].expand(B, K).clone(); v = vx[:, None].expand(B, K).clone(); cc = c[:, None]
    k = torch.zeros(B, K, dtype=torch.long, device=dev); out = [x]; kk = [k]
    for _ in range(1, L):
        xn = x + v
        cr = (x - cc) * (xn - cc) < 0
        kn = k + cr.long()
        bk = b.gather(2, (kn - 1).clamp(0, NB - 1)[..., None]).squeeze(-1) > .5
        turn = cr & (kn <= NB) & bk
        xn = torch.where(turn, 2 * cc - xn, xn); v = torch.where(turn, -v, v)
        lo, hi = xn < R, xn > S - R
        xn = torch.where(lo, 2 * R - xn, xn); xn = torch.where(hi, 2 * (S - R) - xn, xn); v = torch.where(lo | hi, -v, v)
        x, k = xn, kn; out.append(x); kk.append(k)
    return torch.stack(out, -1), torch.stack(kk, -1)       # x (B,K,L), passages so far (B,K,L)


def render2(X, Y, c, W, p, cue_t, cue_b):
    """X (B,K,L) ball x per hypothesis, Y (B,L), c W p cue_t (B,), cue_b (B,K) -> frames (B,K,L,3,S,S), vis (B,K,L,S,S)"""
    B, K, Lh = X.shape
    dx = PX.view(1, 1, 1, 1, S) - X[..., None, None]; dy = PX.view(1, 1, 1, S, 1) - Y[:, None, :, None, None]
    cov = (R + .5 - (dx ** 2 + dy ** 2).sqrt()).clamp(0, 1)
    sc = strip_cov(c - W / 2, W).view(B, 1, 1, 1, S)
    f = BG.view(1, 1, 1, 3, 1, 1) * (1 - cov[:, :, :, None]) + BALL.view(1, 1, 1, 3, 1, 1) * cov[:, :, :, None]
    f = f * (1 - sc[:, :, :, None]) + WALL.view(1, 1, 1, 3, 1, 1) * sc[:, :, :, None]
    dm = (IY.view(1, S, 1) >= 1) & (IY.view(1, S, 1) <= 3) & (IY.view(1, 1, S) >= 8) & (IY.view(1, 1, S) < 8 + (4 + 40 * p).view(B, 1, 1))
    f = torch.where(dm[:, None, None, None], DIAL.view(1, 1, 1, 3, 1, 1), f)
    on = torch.arange(Lh, device=dev)[None] == cue_t[:, None]                              # (B,L)
    cc = torch.where(cue_b[..., None] > .5, BLU, YEL)                                      # (B,K,3)
    f = torch.where(on[:, None, :, None, None, None] & CUEMASK, cc[:, :, None, :, None, None], f)
    return f, cov * (1 - sc)


def first_event(mass, thr=1e-4):
    """first hide/reappear pair: visible >=3 frames, fully hidden (no ball pixel), visible again (any ball pixel = branch revealed). mass (B,L) -> ok, t_hide, t1"""
    v = mass >= thr; B, Lh = v.shape
    h = torch.zeros_like(v); h[:, 3:] = ~v[:, 3:] & v[:, 2:-1] & v[:, 1:-2] & v[:, :-3]
    th = h.float().argmax(1)
    af = (torch.arange(Lh, device=dev)[None] > th[:, None]) & v
    t1 = af.float().argmax(1)
    return h.any(1) & af.any(1), th, t1


def make(B, seed, p=None, mode='train', ell=0, wr=(10., 40.)):
    """mode 'train': random p per clip, cue in half of the clips at a random time before the reappearance.
    mode 'test': p fixed (float); ell>0 puts the cue ell frames before the reappearance (clip dropped if t1-ell<1); ell=0 no cue."""
    if mode == 'train':
        g0 = torch.Generator(device=dev); g0.manual_seed(seed + 7)
        p = torch.tensor(PS, device=dev)[torch.randint(0, 3, (B,), device=dev, generator=g0)]
    d = sample(B, p, seed, wr); g = d['g']
    x, kk = traj(d['xs'], d['vx'], d['c'], d['b'][:, None])
    ncross = kk[:, 0, -1]; tc1 = (kk[:, 0] >= 1).float().argmax(-1)               # number of passages, time of the first one
    t = torch.arange(L, device=dev, dtype=torch.float32)
    Y = fold(d['ys'][:, None] + d['vy'][:, None] * t, HUD + R, S - R)
    none = torch.full((B,), -1, device=dev, dtype=torch.long)
    _, vis = render2(x, Y, d['c'], d['W'], d['p'], none, d['b'][:, :1])
    mass = vis[:, 0].sum((-1, -2)); ok, th, t1 = first_event(mass)
    ok = ok & (ncross >= 1) & (th < tc1) & (tc1 <= t1)                      # the event must be the FIRST passage (the cue refers to it)
    if mode == 'train':
        has = torch.rand(B, device=dev, generator=g) < .5
        tc = 1 + (torch.rand(B, device=dev, generator=g) * (torch.where(ok, t1, torch.full_like(t1, L)) - 1).float()).long()
        cue_t = torch.where(has, tc, none)
    else:
        cue_t = none if ell == 0 else torch.where(ok & (t1 - ell >= 1), t1 - ell, none)
        ok = ok & (t1 - ell >= 1) if ell else ok
    X, _ = render2(x, Y, d['c'], d['W'], d['p'], cue_t, d['b'][:, :1])
    d.update(X=X[:, 0], vis=vis[:, 0], x=x[:, 0], Y=Y, ok=ok, th=th, t1=t1, T=t1 - th, cue_t=cue_t, ncross=ncross)
    return d


def weights(d):
    """Loss weights for predicting frame t+1 (index t). They use frames <= t only, so the optimum stays mu*."""
    vis, c, W = d['vis'], d['c'], d['W']; B = vis.shape[0]
    v = vis.sum((-1, -2)) >= .5
    hid = torch.cummax(v.float(), 1).values.bool() & ~v                    # ball was seen before, hidden now
    fg = nn.functional.max_pool2d(vis[:, :, None].flatten(0, 1), 7, 1, 3).view(B, L, S, S)
    col = PX.view(1, S)
    band = ((col - (c - W / 2)[:, None]).abs() <= 10) | ((col - (c + W / 2)[:, None]).abs() <= 10)
    w = 1 + 20 * fg + 60 * (hid[:, :, None, None] & band[:, None, None, :]).float()
    return w * KEEP


@torch.no_grad()
def posterior(d):
    """Exact mu*_{t+1} = E[x_{t+1} | x_{1..t}] for t=0..L-2. Returns mu (B,L-1,3,S,S) and the weights w (B,K,L)."""
    B = d['X'].shape[0]; b = COMB[None].expand(B, -1, -1)
    xh, _ = traj(d['xs'], d['vx'], d['c'], b)
    Rh, _ = render2(xh, d['Y'], d['c'], d['W'], d['p'], d['cue_t'], b[..., 0])
    cons = ((Rh - d['X'][:, None]).abs().amax((-1, -2, -3)) < 5e-4).float().cummin(-1).values      # (B,K,L)
    pr = torch.where(b > .5, d['p'][:, None, None], 1 - d['p'][:, None, None]).prod(-1)           # (B,K)
    w = cons * pr[..., None]; w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
    return torch.einsum('bkt,bktcyx->btcyx', w[..., :-1], Rh[:, :, 1:]), w


class Net2(Net):
    """Pilot Net + LayerNorm after the GRU projection, GRU recurrence in fp32, weighted/masked loss."""
    def __init__(s, kind, D=256):
        super().__init__(kind, D)
        if kind == 'gru': s.gn = nn.LayerNorm(D)

    def states(s, Z):
        if s.kind == 'gru':
            with torch.autocast('cuda', enabled=False): o = s.gru(Z.float())[0]
            return s.gn(s.proj(o))
        return super().states(Z)

    def loss2(s, X, wg):
        B, Lh = X.shape[:2]; f = s.first
        z, fs = s.enc(X.flatten(0, 1)); Z = z.view(B, Lh, -1)
        fs = [q.view(B, Lh, *q.shape[1:])[:, f:Lh - 1].flatten(0, 1) for q in fs]
        P = s.dec(s.states(Z)[:, f:Lh - 1].flatten(0, 1), fs).view(B, -1, 3, S, S)
        return (wg[:, f:Lh - 1, None] * (P - X[:, f + 1:]) ** 2).mean()
