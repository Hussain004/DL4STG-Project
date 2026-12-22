"""python3 scripts/main/train_ns.py SEED [STEPS]  -> ckpt3/grund_sSEED.pt   (resumes from ckpt3/grund_sSEED.part)
The one-ball GRU without its deepest skip (skipnet.NetNS), otherwise train3.py gru SEED 24000 with CUEFREE=1: same clips, weights, optimiser, schedule as gruc_sSEED."""
import sys, os, time, math, torch
from skipnet import NetNS
from hw3 import *
seed, steps = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 24000
tag = f'grund_s{seed}'; os.makedirs('ckpt3', exist_ok=True); part = f'ckpt3/{tag}.part'
torch.manual_seed(seed)
net = NetNS('gru').to(dev)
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
    w, Rh, vh = post_hyp(d); wk = weightsK(d, w, vh, tt, alive_nc(d, Rh)); del Rh, vh, w           # cue-free weights, as in gruc_s*
    with torch.autocast('cuda', torch.bfloat16):
        l = net.loss3(d['X'], wk, tt)
    opt.zero_grad(set_to_none=True); l.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    ema = l.item() if ema is None else .98 * ema + .02 * l.item()
    if k % 200 == 0 or k == steps - 1:
        print(f'{tag} step {k} loss {ema:.5f} t {time.time()-t0:.0f}s', flush=True)
    if (k + 1) % 2000 == 0 and k + 1 < steps:
        torch.save(dict(sd=net.state_dict(), opt=opt.state_dict(), step=k + 1, ema=ema), part + '.tmp'); os.replace(part + '.tmp', part)
torch.save(dict(sd=net.state_dict(), kind='gru', skip='deepest', seed=seed, steps=steps, KH=KH), f'ckpt3/{tag}.pt')
if os.path.exists(part): os.remove(part)
print('saved', tag, flush=True)
