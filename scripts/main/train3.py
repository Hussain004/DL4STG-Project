"""python3 scripts/main/train3.py KIND SEED STEPS  -> ckpt3/KIND_sSEED.pt  (resumes from ckpt3/KIND_sSEED.part if it exists)
Multi-horizon (KH=8) training. Plain per-pixel MSE against the true future frames; weights use frames <= t only."""
import sys, os, time, math, torch
from hw3 import *
kind, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
CF = os.environ.get('CUEFREE') == '1'                   # weights ignore the cue (the fix); checkpoints get a 'c' suffix: gruc_s0
tag = f'{kind}{"c" if CF else ""}_s{seed}'; os.makedirs('ckpt3', exist_ok=True); part = f'ckpt3/{tag}.part'
torch.manual_seed(seed)
net = NetK(kind).to(dev)
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0)
lr = lambda k: 1e-3 * min(1, (k + 1) / 300) * (.05 + .95 * .5 * (1 + math.cos(math.pi * k / steps)))
k0, ema = 0, None
if os.path.exists(part):
    ck = torch.load(part); net.load_state_dict(ck['sd']); opt.load_state_dict(ck['opt']); k0, ema = ck['step'], ck['ema']
    print('resumed', tag, 'at step', k0, flush=True)
print(tag, 'core params', net.core_params(), 'total', sum(p.numel() for p in net.parameters()), flush=True)
t0 = time.time()
for k in range(k0, steps):
    for g in opt.param_groups: g['lr'] = lr(k)
    d = make(24, seed=seed * 10_000_000 + k, mode='train')
    tt = torch.arange(net.first + k % 2, L - 1, 2, device=dev)
    w, Rh, vh = post_hyp(d); wk = weightsK(d, w, vh, tt, alive_nc(d, Rh) if CF else None); del Rh, vh, w
    with torch.autocast('cuda', torch.bfloat16):
        l = net.loss3(d['X'], wk, tt)
    opt.zero_grad(set_to_none=True); l.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    ema = l.item() if ema is None else .98 * ema + .02 * l.item()
    if k % 200 == 0 or k == steps - 1:
        print(f'{tag} step {k} loss {ema:.5f} t {time.time()-t0:.0f}s', flush=True)
    if (k + 1) % 2000 == 0 and k + 1 < steps:
        torch.save(dict(sd=net.state_dict(), opt=opt.state_dict(), step=k + 1, ema=ema), part + '.tmp'); os.replace(part + '.tmp', part)
torch.save(dict(sd=net.state_dict(), kind=kind, seed=seed, steps=steps, KH=KH), f'ckpt3/{tag}.pt')
if os.path.exists(part): os.remove(part)
print('saved', tag, flush=True)
