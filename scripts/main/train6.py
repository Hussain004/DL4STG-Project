"""python3 scripts/main/train6.py KIND SEED STEPS  -> ckpt6/KIND2_sSEED.pt   (KIND = gru|tfull|t8|t16|ssm|slot; resumes from ckpt6/*.part)
Two-ball world (hw6). Same as train4.py (same nets, loss, optimiser settings, steps), only the clips, posterior and weights change."""
import sys, os, time, math, torch
from hw4 import mk
from hw6 import *
kind, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tag = os.environ.get('TAG') or f'{kind}2_s{seed}'; os.makedirs('ckpt6', exist_ok=True); part = f'ckpt6/{tag}.part'
torch.manual_seed(seed)
net = mk(kind).to(dev); hp = getattr(net, 'hp', dict(lr=1e-3, warm=300, clip=1., stride=2))
opt = torch.optim.AdamW(net.parameters(), hp['lr'], weight_decay=0)
lr = lambda k: hp['lr'] * min(1, (k + 1) / hp['warm']) * (.05 + .95 * .5 * (1 + math.cos(math.pi * k / steps)))
k0, ema, skips, bad = 0, None, 0, 0
if os.path.exists(part):
    ck = torch.load(part); net.load_state_dict(ck['sd']); opt.load_state_dict(ck['opt']); k0, ema = ck['step'], ck['ema']
    print('resumed', tag, 'at step', k0, flush=True)
print(tag, 'core params', net.core_params(), 'total', sum(p.numel() for p in net.parameters()), 'hp', hp, flush=True)
t0 = time.time()
for k in range(k0, steps):
    for g in opt.param_groups: g['lr'] = lr(k)
    d = make6(24, seed=seed * 10_000_000 + k, mode='train')
    tt = torch.arange(net.first + k % hp['stride'], L - 1, hp['stride'], device=dev)
    w, Rh, vh = post_hyp6(d); wk = weightsK6(d, w, vh, tt); del Rh, vh, w
    with torch.autocast('cuda', torch.bfloat16):
        l = net.loss3(d['X'], wk, tt)
    opt.zero_grad(set_to_none=True); l.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), hp['clip'])
    if torch.isfinite(l) and torch.isfinite(gn):
        opt.step(); bad = 0; ema = l.item() if ema is None else .98 * ema + .02 * l.item()
    else:                                                    # a non-finite step would poison the weights for good (slot 72k died this way near step 12k)
        opt.zero_grad(set_to_none=True); skips += 1; bad += 1
        if bad >= 25: sys.exit(f'{tag}: {bad} non-finite steps in a row at step {k}')
    if k % 200 == 0 or k == steps - 1:
        print(f'{tag} step {k} loss {ema if ema is not None else float("nan"):.5f} skipped {skips} t {time.time()-t0:.0f}s', flush=True)
    if (k + 1) % 2000 == 0 and k + 1 < steps:
        torch.save(dict(sd=net.state_dict(), opt=opt.state_dict(), step=k + 1, ema=ema), part + '.tmp'); os.replace(part + '.tmp', part)
torch.save(dict(sd=net.state_dict(), kind=kind, seed=seed, steps=steps, KH=KH), f'ckpt6/{tag}.pt')
if os.path.exists(part): os.remove(part)
print('saved', tag, flush=True)
