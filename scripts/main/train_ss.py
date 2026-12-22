"""python3 scripts/main/train_ss.py SEED [STEPS]  -> ckpt3/gruss_sSEED.pt      (H3: the one-ball GRU trained with scheduled sampling; EPS=0.25 sets the final share)
python3 scripts/main/train_ss.py check          -> self-check on CPU (CPU=1 PYTHONPATH=src:scripts/main)
Same as `train3.py gru SEED 24000` with CUEFREE=1 (the baseline gruc_s*: same clips, seeds, weights, optimiser, schedule), with one change in the input.
Scheduled sampling, two-pass approximation: pass 1 runs the model on the true clip without gradient and keeps its horizon-1 forecast of every frame.
Pass 2 replaces each frame t >= 1 of the encoder input, with probability eps(k), by that forecast, and the loss compares the forecasts with the TRUE frames.
eps(k) ramps linearly from 0 to EPS over the first half of the steps, then stays. The one-frame cue light is never replaced (a forecast cannot contain it).
Not the sequential procedure of Bengio et al. (2015): the replaced frame comes from a forecast made on true frames, not on earlier replaced ones."""
import os, sys
if os.environ.get('CPU'):                                          # load hw.py with dev = 'cpu' (same trick as presentation/final/frames.py)
    import importlib.util, types
    _o = importlib.util.find_spec('hw').origin; _m = types.ModuleType('hw'); _m.__file__ = _o
    exec(compile(open(_o).read().replace("dev = 'cuda'", "dev = 'cpu'"), _o, 'exec'), _m.__dict__); sys.modules['hw'] = _m
import time, math, torch
from hw3 import *


def ss_input(net, X, eps, cue_t):
    """X (B,L,3,S,S) true clips -> same shape, a random share eps of frames 1..L-1 replaced by the model's own horizon-1 forecast (no gradient)."""
    if eps <= 0: return X
    B, Lh = X.shape[:2]
    with torch.no_grad():
        z, fs = net.enc(X.flatten(0, 1)); St = net.states(z.view(B, Lh, -1))
        fa = [q.view(B, Lh, *q.shape[1:])[:, :Lh - 1].flatten(0, 1) for q in fs]
        P1 = net.decK(St[:, :Lh - 1].flatten(0, 1), fa).view(B, Lh - 1, KH, 3, S, S)[:, :, 0].float()      # P1[:, t] = forecast of frame t+1 from frames <= t
    swap = (torch.rand(B, Lh - 1, device=X.device) < eps) & (torch.arange(1, Lh, device=X.device)[None] != cue_t[:, None])
    return torch.cat([X[:, :1], torch.where(swap[..., None, None, None], P1.to(X.dtype), X[:, 1:])], 1)


def ss_loss(net, X, wk, tt, eps, cue_t):
    """NetK.loss3 with the encoder input ss_input(...) and the true clip as target (loss3 uses X for both, so it cannot be called with the mixed clip)."""
    B, Lh = X.shape[:2]; Xin = ss_input(net, X, eps, cue_t)
    z, fs = net.enc(Xin.flatten(0, 1)); Z = z.view(B, Lh, -1)
    fs = [q.view(B, Lh, *q.shape[1:])[:, tt].flatten(0, 1) for q in fs]
    P = net.decK(net.states(Z)[:, tt].flatten(0, 1), fs).view(B, len(tt), KH, 3, S, S); tot = 0.
    for h in range(1, KH + 1):
        m = tt + h <= Lh - 1
        tot = tot + (wk[:, m, h - 1].unsqueeze(2) * (P[:, m, h - 1].float() - X[:, tt[m] + h]) ** 2).mean()
    return tot / KH


def check():
    torch.manual_seed(0); net = NetK('gru').to(dev); d = make(8, seed=7, mode='train'); X, cue = d['X'], d['cue_t']
    tt = torch.arange(0, L - 1, 2, device=dev); w, Rh, vh = post_hyp(d); wk = weightsK(d, w, vh, tt, alive_nc(d, Rh))
    a, b = ss_loss(net, X, wk, tt, 0., cue), net.loss3(X, wk, tt)
    assert torch.equal(a, b), ('eps=0 must give exactly NetK.loss3', a.item(), b.item())
    Xin = ss_input(net, X, 1., cue); has = cue >= 0; assert has.any(), 'no clip with a cue in the check batch'
    same = (Xin == X).flatten(2).all(-1)                                                       # (B,L): frame unchanged
    assert same[:, 0].all(), 'frame 0 must stay'
    assert same[has, cue[has]].all(), 'the cue frame must stay'
    assert not same[:, 1:].all(), 'eps=1 must replace frames'
    assert int((~same).sum()) == X.shape[0] * (L - 1) - int(has.sum()), 'eps=1 must replace every frame except the cue frames'
    l = ss_loss(net, X, wk, tt, 1., cue); l.backward(); g = torch.stack([p.grad.norm() for p in net.parameters() if p.grad is not None])
    assert torch.isfinite(l) and torch.isfinite(g).all(), 'loss or gradient not finite'
    print('check ok: eps=0 equals loss3 (%.5f), eps=1 loss %.5f, %d of %d frames replaced' % (b.item(), l.item(), int((~same).sum()), X.shape[0] * (L - 1)))


if __name__ == '__main__':
    if sys.argv[1] == 'check': check(); sys.exit()
    seed, steps = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 24000; EPS = float(os.environ.get('EPS', .25))
    # SUF=5 with EPS=.5 gives gruss5_s*, so the first run (gruss_s*, EPS .25) is never touched
    tag = f'gruss{os.environ.get("SUF", "")}_s{seed}'; os.makedirs('ckpt3', exist_ok=True); part = f'ckpt3/{tag}.part'
    torch.manual_seed(seed)
    net = NetK('gru').to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0)
    lr = lambda k: 1e-3 * min(1, (k + 1) / 300) * (.05 + .95 * .5 * (1 + math.cos(math.pi * k / steps)))
    eps = lambda k: EPS * min(1., k / (.5 * steps))
    k0, ema, skips, bad = 0, None, 0, 0
    if os.path.exists(part):
        ck = torch.load(part); net.load_state_dict(ck['sd']); opt.load_state_dict(ck['opt']); k0, ema = ck['step'], ck['ema']
        print('resumed', tag, 'at step', k0, flush=True)
    print(tag, 'core params', net.core_params(), 'total', sum(p.numel() for p in net.parameters()), 'EPS', EPS, flush=True)
    t0 = time.time()
    for k in range(k0, steps):
        for g in opt.param_groups: g['lr'] = lr(k)
        d = make(24, seed=seed * 10_000_000 + k, mode='train')                                  # same clips as train3.py
        tt = torch.arange(net.first + k % 2, L - 1, 2, device=dev)
        w, Rh, vh = post_hyp(d); wk = weightsK(d, w, vh, tt, alive_nc(d, Rh)); del Rh, vh, w     # cue-free weights, as in gruc_s*
        with torch.autocast('cuda', torch.bfloat16):
            l = ss_loss(net, d['X'], wk, tt, eps(k), d['cue_t'])
        opt.zero_grad(set_to_none=True); l.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if torch.isfinite(l) and torch.isfinite(gn): opt.step(); bad = 0; ema = l.item() if ema is None else .98 * ema + .02 * l.item()
        else:
            opt.zero_grad(set_to_none=True); skips += 1; bad += 1
            if bad >= 25: sys.exit(f'{tag}: {bad} non-finite steps in a row at step {k}')
        if k % 200 == 0 or k == steps - 1:
            print(f'{tag} step {k} eps {eps(k):.3f} loss {ema if ema is not None else float("nan"):.5f} skipped {skips} t {time.time()-t0:.0f}s', flush=True)
        if (k + 1) % 2000 == 0 and k + 1 < steps:
            torch.save(dict(sd=net.state_dict(), opt=opt.state_dict(), step=k + 1, ema=ema), part + '.tmp'); os.replace(part + '.tmp', part)
    torch.save(dict(sd=net.state_dict(), kind='gru', seed=seed, steps=steps, KH=KH), f'ckpt3/{tag}.pt')
    if os.path.exists(part): os.remove(part)
    print('saved', tag, flush=True)
