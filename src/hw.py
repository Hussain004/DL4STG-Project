"""Hiding world: 2D balls pass behind a full-height strip. World + 4 memory designs + metrics."""
import torch, torch.nn as nn, torch.nn.functional as F
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')
dev = 'cuda'
S, R, L = 64, 4.0, 64                       # frame size, ball radius, clip length
BG = torch.tensor([.08, .08, .12], device=dev)
STRIP = torch.tensor([.55, .55, .58], device=dev)
COL = torch.tensor([[1., .25, .25], [.25, 1., .35]], device=dev)   # ball 0 red, ball 1 green
PX = torch.arange(S, device=dev, dtype=torch.float32) + .5


def reflect(c, v, t):                       # position of a ball bouncing between walls at R and S-R
    Lr = S - 2 * R
    u = (c - R + v * t) % (2 * Lr)
    return R + torch.where(u > Lr, 2 * Lr - u, u)


def gen(B, wr=(6, 40), vr=(.9, 1.6), toward=.85, d=14., seed=0):
    """B clips with 2 balls each. Strip width W and ball speed set the hiding time ~ (W-2R)/vx."""
    g = torch.Generator(device=dev); g.manual_seed(seed)
    U = lambda *s: torch.rand(*s, device=dev, generator=g)
    W = wr[0] + (wr[1] - wr[0]) * U(B)
    x0 = 32 + 8 * (U(B) - .5) - W / 2
    side = (U(B, 2) < .5).float() * 2 - 1                              # -1 start left of strip, +1 right
    lh = (x0 - R)[:, None]; ll = torch.clamp(lh - d, min=R)
    rl = (x0 + W + R)[:, None]; rh = torch.clamp(rl + d, max=S - R)
    u = U(B, 2)
    xs = torch.where(side < 0, ll + u * (lh - ll), rl + u * (rh - rl))
    sp = vr[0] + (vr[1] - vr[0]) * U(B, 2)
    tow = (U(B, 2) < toward).float() * 2 - 1
    vx = -side * sp * tow
    ys = R + (S - 2 * R) * U(B, 2); vy = 1.6 * (U(B, 2) - .5)
    t = torch.arange(L, device=dev, dtype=torch.float32)
    X = reflect(xs[..., None], vx[..., None], t); Y = reflect(ys[..., None], vy[..., None], t)
    return dict(pos=torch.stack([X, Y], -1).permute(0, 2, 1, 3), x0=x0, W=W)   # pos (B,L,2,2)


def strip_cov(x0, W):                        # (B,S) coverage of each column by the strip
    c = torch.arange(S, device=dev, dtype=torch.float32)
    return (torch.minimum(c + 1, (x0 + W)[:, None]) - torch.maximum(c, x0[:, None])).clamp(0, 1)


def render(pos, x0, W, active=(1., 1.)):
    """pos (B,T,n,2) -> frames (B,T,3,S,S), visible ball coverage (B,T,n,S,S)"""
    B, T, n, _ = pos.shape
    dx = PX.view(1, 1, 1, 1, S) - pos[..., 0][..., None, None]
    dy = PX.view(1, 1, 1, S, 1) - pos[..., 1][..., None, None]
    cov = (R + .5 - (dx ** 2 + dy ** 2).sqrt()).clamp(0, 1)
    cov = cov * torch.tensor(active[:n], device=dev).view(1, 1, n, 1, 1)
    sc = strip_cov(x0, W).view(B, 1, 1, 1, S)
    f = BG.view(1, 1, 3, 1, 1).expand(B, T, 3, S, S)
    for i in range(n):
        a = cov[:, :, i:i + 1]; f = f * (1 - a) + COL[i].view(1, 1, 3, 1, 1) * a
    f = f * (1 - sc) + STRIP.view(1, 1, 3, 1, 1) * sc
    return f, cov * (1 - sc)


def events(vis, tmin=17, thr=.5):
    """Hiding events: ball visible >=3 frames, hidden T frames, reappears at t1. vis (B,L,n,S,S) visible coverage."""
    m = vis.sum((-1, -2)).cpu().numpy(); ev = []
    for b in range(m.shape[0]):
        for i in range(m.shape[2]):
            v = m[b, :, i] >= thr; t = 3
            while t < L:
                if (not v[t]) and v[t - 1] and v[t - 2] and v[t - 3]:
                    t1 = t
                    while t1 < L and not v[t1]: t1 += 1
                    if t1 + 5 <= L and t1 >= tmin: ev.append((b, i, t, t1, t1 - t))
                    t = t1
                t += 1
    return ev                                  # (episode, ball, t_hidden_start, t_reappear, T)


class Net(nn.Module):
    """Same conv encoder/decoder for everyone; only the memory core differs.
    kind: gru | t8 | t16 | tfull   (tN = transformer over the last N frames, tfull = causal over the whole clip)"""
    def __init__(s, kind, D=256):
        super().__init__()
        s.kind, s.D = kind, D
        s.K = {'gru': None, 't8': 8, 't16': 16, 'tfull': None}[kind]
        s.first = (s.K - 1) if s.K else 0
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GELU())
        d = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GELU())
        s.e = nn.ModuleList([c(3, 32), c(32, 64), c(64, 128), c(128, 256)]); s.efc = nn.Linear(4096, D)
        s.dfc = nn.Linear(D, 4096)
        s.d = nn.ModuleList([d(512, 128), d(256, 64), d(128, 32), nn.ConvTranspose2d(64, 3, 4, 2, 1)])
        if kind == 'gru':
            s.gru = nn.GRU(D, 576, batch_first=True); s.proj = nn.Linear(576, D)
        else:
            s.pos = nn.Parameter(torch.randn(s.K or L, D) * .02)
            s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 512, 0., 'gelu', batch_first=True, norm_first=True),
                                         3, enable_nested_tensor=False)
            s.norm = nn.LayerNorm(D)

    def core_params(s):
        return sum(p.numel() for n, p in s.named_parameters() if not n.startswith(('e.', 'd.', 'efc.', 'dfc.')))

    def enc(s, x):                              # frame -> (embedding, skip feature maps of this frame)
        fs = []
        for l in s.e: x = l(x); fs.append(x)
        return s.efc(x.flatten(1)), fs

    def dec(s, state, fs):                      # memory state + the current frame's features -> next frame
        h = torch.cat([s.dfc(state).view(-1, 256, 4, 4), fs[3]], 1)
        h = torch.cat([s.d[0](h), fs[2]], 1); h = torch.cat([s.d[1](h), fs[1]], 1); h = torch.cat([s.d[2](h), fs[0]], 1)
        return torch.sigmoid(s.d[3](h))

    def states(s, Z):                           # Z (B,L,D) -> state after seeing frame t, (B,L,D)
        B, Lh, D = Z.shape
        if s.kind == 'gru': return s.proj(s.gru(Z)[0])
        if s.K is None:
            m = nn.Transformer.generate_square_subsequent_mask(Lh).to(Z.device)
            return s.norm(s.tf(Z + s.pos[:Lh], mask=m, is_causal=True))
        w = Z.unfold(1, s.K, 1).permute(0, 1, 3, 2).reshape(-1, s.K, D)
        h = s.norm(s.tf(w + s.pos)[:, -1]).view(B, Lh - s.K + 1, D)
        return F.pad(h, (0, 0, s.K - 1, 0))     # zeros where fewer than K frames exist

    def state_at(s, Z, tend):                   # Z (E,L,D); state after frame tend[e]
        ar = torch.arange(len(tend), device=Z.device)
        if s.K is None: return s.states(Z)[ar, tend]
        idx = tend[:, None] - s.K + 1 + torch.arange(s.K, device=Z.device)
        return s.norm(s.tf(Z[ar[:, None], idx] + s.pos)[:, -1])

    def loss(s, X, fg, fgE):                    # next-frame prediction; ball pixels up-weighted, reappearance pixels even more
        B, Lh = X.shape[:2]; f = s.first
        z, fs = s.enc(X.flatten(0, 1)); Z = z.view(B, Lh, -1)
        fs = [q.view(B, Lh, *q.shape[1:])[:, f:Lh - 1].flatten(0, 1) for q in fs]
        P = s.dec(s.states(Z)[:, f:Lh - 1].flatten(0, 1), fs).view(B, -1, 3, S, S)
        w = 1 + 20 * fg[:, f + 1:].unsqueeze(2) + 300 * fgE[:, f + 1:].unsqueeze(2)
        return (w * (P - X[:, f + 1:]) ** 2).mean()


@torch.no_grad()
def rollout(net, Zep, FS, b_idx, tr, steps=5):
    """Open loop: true frames up to t_r-1, then the model feeds on its own predictions for `steps` frames."""
    Z = Zep[b_idx].clone(); ar = torch.arange(len(tr), device=dev); out = []
    last = [f[b_idx, tr - 1] for f in FS]                       # skip features of the last true frame
    for k in range(steps):
        p = net.dec(net.state_at(Z, tr - 1 + k), last); out.append(p)
        Z[ar, tr + k], last = net.enc(p)
    return torch.stack(out, 1)                  # (E,steps,3,S,S): predictions of frames t_r .. t_r+steps-1


_P = None
def ball_stats(pred, tvis, sc, i, tother=None):
    """Right place / right time / right object for ball i in a predicted frame.
    Unmix the frame into per-ball colour maps, look only at pixels clear of the strip."""
    global _P
    if _P is None: _P = torch.linalg.pinv((COL - BG).T)
    keep = (sc <= 1e-6).float()[:, None, :]
    co = torch.einsum('kc,ecyx->ekyx', _P, pred - BG.view(1, 3, 1, 1))
    thr = lambda q: ((q - .25) / .75).clamp(0, 1)       # ignore pixels <25% ball-coloured: faint background noise must not move the centroid
    a = thr(co[:, i]) * keep; t = thr(tvis) * keep
    ma, mt = a.sum((-1, -2)), t.sum((-1, -2))
    cen = lambda m, mass: torch.stack([(m * PX.view(1, 1, S)).sum((-1, -2)), (m * PX.view(1, S, 1)).sum((-1, -2))], -1) / mass.clamp_min(1e-6)[:, None]
    err = (cen(a, ma) - cen(t, mt)).norm(dim=-1)
    valid = mt >= 5
    mw = (thr(co[:, 1 - i]) * keep).sum((-1, -2))                         # wrong-colour mass the model painted outside the strip
    mwt = 0 if tother is None else (thr(tother) * keep).sum((-1, -2))     # ... minus what is genuinely there (other ball)
    fa = True if tother is None else (mw <= mwt + .5 * mt)                 # false-alarm check only when the other ball's coverage is supplied
    return valid & (ma >= .3 * mt) & (err <= 3.) & fa, err, ma / mt.clamp_min(1e-6), valid


def reappear_weight(vis):
    """pixels of a ball in the first frame it is visible again after >=2 hidden frames (training-loss emphasis only)"""
    v = vis.sum((-1, -2)) >= .5
    r = v[:, 2:] & ~v[:, 1:-1] & ~v[:, :-2]
    r = F.pad(r, (0, 0, 2, 0))
    return (vis * r[..., None, None]).sum(2).clamp(0, 1)
