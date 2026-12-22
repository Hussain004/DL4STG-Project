"""Two-ball hiding world (hw6). Same wall, same ambiguity dial, same networks as hw2/hw3, but TWO balls of the SAME colour.

World. Each ball has its own start, speed and y-motion. At each of its first NB2 crossings of the wall centre c it continues (1-p) or
turns back (p), and the turned ball is the mirror image about c, exactly as in hw2. Both balls share W, c and p. Balls do not collide
(they pass through each other). There is NO cue light: a cue cannot say which of two identical balls it is about.
Posterior. Hypothesis = (branch vector of ball 0, branch vector of ball 1) in {0,1}^(2*NB2) -> 16 hypotheses. Each is rendered as a union of
the two discs and kept while it matches every observed frame, so labels never matter (relabelling the balls gives the same frames).
Identifiability guard. The posterior reads each ball's true start and velocity, which is exact only if the frames pin both balls down.
Balls start >= 3 px from the wall and move <= 1.6 px/frame, so each is visible for >= 7 frames. A test event is valid only if the two
discs never come within 2R+2 px while both are visible up to the prediction time t*. In training, prediction times after such a
contact get weight 0, so the target stays the exact conditional mean."""
import torch, torch.nn as nn
from hw3 import *                                                   # constants, NetK, hw2 helpers (fold, first_event, ...)

NB2 = 2                                                             # passages per ball that can turn (later ones always continue)
COMB6 = torch.tensor([[(i >> k) & 1 for k in range(2 * NB2)] for i in range(2 ** (2 * NB2))], device=dev, dtype=torch.float32)   # (16,4)
MINSEP = 2 * R + 2


def traj6(xs, vx, c, b):
    """xs,vx,c (B,), b (B,K,nb) -> x (B,K,L), passages so far (B,K,L). Same dynamics as hw2.traj, any number of turn bits."""
    B, K, nb = b.shape
    x = xs[:, None].expand(B, K).clone(); v = vx[:, None].expand(B, K).clone(); cc = c[:, None]
    k = torch.zeros(B, K, dtype=torch.long, device=dev); out = [x]; kk = [k]
    for _ in range(1, L):
        xn = x + v
        cr = (x - cc) * (xn - cc) < 0
        kn = k + cr.long()
        bk = b.gather(2, (kn - 1).clamp(0, nb - 1)[..., None]).squeeze(-1) > .5
        turn = cr & (kn <= nb) & bk
        xn = torch.where(turn, 2 * cc - xn, xn); v = torch.where(turn, -v, v)
        lo, hi = xn < R, xn > S - R
        xn = torch.where(lo, 2 * R - xn, xn); xn = torch.where(hi, 2 * (S - R) - xn, xn); v = torch.where(lo | hi, -v, v)
        x, k = xn, kn; out.append(x); kk.append(k)
    return torch.stack(out, -1), torch.stack(kk, -1)


def draw_ball(U, B, c, W, tw):
    x0, x1 = c - W / 2, c + W / 2
    left = U(B) < .5
    lo = torch.where(left, torch.full_like(c, R), torch.clamp(x1 + R + 3, max=S - R))
    hi = torch.where(left, torch.clamp(x0 - R - 3, min=R), torch.full_like(c, S - R))
    xs = lo + (hi - lo) * U(B)
    sp = .5 + 1.1 * U(B)
    toward = U(B) < tw
    vx = sp * torch.where(left, 1., -1.) * torch.where(toward, 1., -1.)
    ys = HUD + R + (S - R - HUD - R) * U(B); vy = 1.6 * (U(B) - .5)
    return xs, vx, ys, vy


def sample6(B, p, seed, wr=(10., 40.), tw=.5):
    g = torch.Generator(device=dev); g.manual_seed(seed)
    U = lambda *s: torch.rand(*s, device=dev, generator=g)
    W = wr[0] + (wr[1] - wr[0]) * U(B)
    c = torch.round(2 * (32 + 8 * (U(B) - .5))) / 2
    xs0, vx0, ys0, vy0 = draw_ball(U, B, c, W, tw); xs1, vx1, ys1, vy1 = draw_ball(U, B, c, W, tw)
    pv = p if torch.is_tensor(p) else torch.full((B,), float(p), device=dev)
    b = (U(B, 2 * NB2) < pv[:, None]).float()                       # cols 0..NB2-1 ball 0, NB2.. ball 1
    return dict(W=W, c=c, xs0=xs0, vx0=vx0, ys0=ys0, vy0=vy0, xs1=xs1, vx1=vx1, ys1=ys1, vy1=vy1, p=pv, b=b, g=g)


def render6(X0, X1, Y0, Y1, c, W, p, balls=False):
    """X0,X1 (B,K,L) ball x per hypothesis, Y0,Y1 (B,L) -> frames (B,K,L,3,S,S) and union visible coverage (B,K,L,S,S).
    balls=True also returns the visible coverage of each ball alone."""
    B, K, Lh = X0.shape
    def cov(X, Y):
        dx = PX.view(1, 1, 1, 1, S) - X[..., None, None]; dy = PX.view(1, 1, 1, S, 1) - Y[:, None, :, None, None]
        return (R + .5 - (dx ** 2 + dy ** 2).sqrt()).clamp(0, 1)
    c0, c1 = cov(X0, Y0), cov(X1, Y1)
    cv = 1 - (1 - c0) * (1 - c1)
    sc = strip_cov(c - W / 2, W).view(B, 1, 1, 1, S)
    f = BG.view(1, 1, 1, 3, 1, 1) * (1 - cv[:, :, :, None]) + BALL.view(1, 1, 1, 3, 1, 1) * cv[:, :, :, None]
    f = f * (1 - sc[:, :, :, None]) + WALL.view(1, 1, 1, 3, 1, 1) * sc[:, :, :, None]
    dm = (IY.view(1, S, 1) >= 1) & (IY.view(1, S, 1) <= 3) & (IY.view(1, 1, S) >= 8) & (IY.view(1, 1, S) < 8 + (4 + 40 * p).view(B, 1, 1))
    f = torch.where(dm[:, None, None, None], DIAL.view(1, 1, 1, 3, 1, 1), f)
    if balls: return f, cv * (1 - sc), c0 * (1 - sc), c1 * (1 - sc)
    return f, cv * (1 - sc)


def make6(B, seed, p=None, mode='train', tw=.5, wr=(10., 40.), dd=None):
    """mode 'train': random p per clip (all clips are used). mode 'test': p fixed; clip valid ('ok') if all balls hide, any reappears
    (event), >=1 ball made an unobserved passage by t*, and the discs never touched before t*. No cue in either mode."""
    if mode == 'train':
        g0 = torch.Generator(device=dev); g0.manual_seed(seed + 7)
        p = torch.tensor(PS, device=dev)[torch.randint(0, 3, (B,), device=dev, generator=g0)]
    d = sample6(B, p, seed, wr, tw) if dd is None else dd                 # dd: ready-made latents (label-swap check)
    b = d['b'][:, None]
    x0, k0 = traj6(d['xs0'], d['vx0'], d['c'], b[..., :NB2]); x1, k1 = traj6(d['xs1'], d['vx1'], d['c'], b[..., NB2:])
    t = torch.arange(L, device=dev, dtype=torch.float32)
    Y0 = fold(d['ys0'][:, None] + d['vy0'][:, None] * t, HUD + R, S - R); Y1 = fold(d['ys1'][:, None] + d['vy1'][:, None] * t, HUD + R, S - R)
    X, vis, v0, v1 = render6(x0, x1, Y0, Y1, d['c'], d['W'], d['p'], balls=True)
    m0, m1 = v0[:, 0].sum((-1, -2)), v1[:, 0].sum((-1, -2)); vm = torch.stack([m0, m1], 1)           # (B,2,L) visible mass per ball
    ok, th, t1 = first_event(m0 + m1)                                                                   # all balls hidden, then any ball reappears
    ar = torch.arange(L, device=dev)[None]
    near = (m0 >= .5) & (m1 >= .5) & (((x0[:, 0] - x1[:, 0]) ** 2 + (Y0 - Y1) ** 2).sqrt() < MINSEP)
    contact_t = torch.where(near.any(1), near.float().argmax(1), torch.full_like(t1, L))
    ts = (t1 - 1).clamp(min=0)[:, None]                                                                 # t1=0 when there is no event (clip is not ok)
    nun = torch.zeros_like(t1)
    for m, k in ((m0, k0[:, 0]), (m1, k1[:, 0])):                                                       # passage made after the ball was last seen
        lv = ((m >= 1e-4) & (ar <= ts)).long().mul(ar).amax(1)
        nun += ((k.gather(1, ts)[:, 0] - k.gather(1, lv[:, None])[:, 0]) > 0).long()
    none = torch.full((B,), -1, device=dev, dtype=torch.long)
    if mode == 'test': ok = ok & (nun >= 1) & (contact_t >= t1)
    d.update(X=X[:, 0], vis=vis[:, 0], vm=vm, Y0=Y0, Y1=Y1, ok=ok, th=th, t1=t1, T=t1 - th, cue_t=none, nunres=nun, contact_t=contact_t,
             x0=x0[:, 0], x1=x1[:, 0])
    return d


@torch.no_grad()
def post_hyp6(d):
    """w (B,16,L): posterior weight of every hypothesis after frames <= t. Rh (B,16,L,3,S,S) renders, vh union visible coverage."""
    B = d['X'].shape[0]; b = COMB6[None].expand(B, -1, -1)
    xh0, _ = traj6(d['xs0'], d['vx0'], d['c'], b[..., :NB2]); xh1, _ = traj6(d['xs1'], d['vx1'], d['c'], b[..., NB2:])
    Rh, vh = render6(xh0, xh1, d['Y0'], d['Y1'], d['c'], d['W'], d['p'])
    cons = ((Rh - d['X'][:, None]).abs().amax((-1, -2, -3)) < 5e-4).float().cummin(-1).values
    pr = torch.where(b > .5, d['p'][:, None, None], 1 - d['p'][:, None, None]).prod(-1)
    w = cons * pr[..., None]; w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
    return w, Rh, vh


@torch.no_grad()
def weightsK6(d, w, vh, tt):
    """Like hw3.weightsK: 1 everywhere, +20 near where any still-possible hypothesis shows a ball at t+h, +40 more of that if some ball
    seen before is hidden now (the number of hidden balls is visible in the frames: there are always two). Prediction times after a
    contact get 0, because after it the posterior would read more than the frames show."""
    B = vh.shape[0]
    vis = d['vm'] >= .5                                                                   # (B,2,L)
    hid = (torch.cummax(vis.float(), 2).values.bool() & ~vis).any(1).float()              # (B,L)
    alive = (w > 0).float()
    out = torch.zeros(B, len(tt), KH, S, S, device=dev)
    for h in range(1, KH + 1):
        m = tt + h <= L - 1; ti = tt[m]
        fg = (alive[:, :, ti, None, None] * vh[:, :, ti + h]).amax(1)
        fg = nn.functional.max_pool2d(fg.flatten(0, 1)[:, None], 7, 1, 3).view(B, len(ti), S, S)
        out[:, m, h - 1] = 1 + 20 * fg + 40 * fg * hid[:, ti, None, None]
    return out * KEEP * (tt[None, :] < d['contact_t'][:, None]).float()[:, :, None, None, None]
