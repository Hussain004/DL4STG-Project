"""python3 scripts/main/train4.py KIND SEED STEPS  -> ckpt3/KINDc_sSEED.pt   (KIND = gru|tfull|t8|t16|ssm|slot; cue-free weights always on)
Same as train3.py but builds the net with hw4.mk and takes lr / warm-up / clip / time stride from net.hp (slot model uses SAVi-like settings)."""
import sys, os, time, math, torch
from hw4 import *
kind, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tag = f'{kind}c_s{seed}'; os.makedirs('ckpt3', exist_ok=True); part = f'ckpt3/{tag}.part'
torch.manual_seed(seed)
net = mk(kind).to(dev); hp = net.hp
opt = torch.optim.AdamW(net.parameters(), hp['lr'], weight_decay=0)
lr = lambda k: hp['lr'] * min(1, (k + 1) / hp['warm']) * (.05 + .95 * .5 * (1 + math.cos(math.pi * k / steps)))
k0, ema = 0, None
if os.path.exists(part):
    ck = torch.load(part); net.load_state_dict(ck['sd']); opt.load_state_dict(ck['opt']); k0, ema = ck['step'], ck['ema']
    print('resumed', tag, 'at step', k0, flush=True)
print(tag, 'core params', net.core_params(), 'total', sum(p.numel() for p in net.parameters()), 'hp', hp, flush=True)
t0 = time.time()
for k in range(k0, steps):
    for g in opt.param_groups: g['lr'] = lr(k)
    d = make(24, seed=seed * 10_000_000 + k, mode='train')
    tt = torch.arange(net.first + k % hp['stride'], L - 1, hp['stride'], device=dev)
    w, Rh, vh = post_hyp(d); wk = weightsK(d, w, vh, tt, alive_nc(d, Rh)); del Rh, vh, w
    with torch.autocast('cuda', torch.bfloat16):
        l = net.loss3(d['X'], wk, tt)
    opt.zero_grad(set_to_none=True); l.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), hp['clip']); opt.step()
    ema = l.item() if ema is None else .98 * ema + .02 * l.item()
    if k % 200 == 0 or k == steps - 1:
        print(f'{tag} step {k} loss {ema:.5f} t {time.time()-t0:.0f}s', flush=True)
    if (k + 1) % 2000 == 0 and k + 1 < steps:
        torch.save(dict(sd=net.state_dict(), opt=opt.state_dict(), step=k + 1, ema=ema), part + '.tmp'); os.replace(part + '.tmp', part)
torch.save(dict(sd=net.state_dict(), kind=kind, seed=seed, steps=steps, KH=KH), f'ckpt3/{tag}.pt')
if os.path.exists(part): os.remove(part)
print('saved', tag, flush=True)
