"""How big is the ambiguity A when the target is h frames after the last hidden frame? (p=.5, no cue, exact posterior)"""
import torch
from hw2 import *
msum = lambda a: (a ** 2 * KEEP).sum((-1, -2, -3))
H = 8; A = torch.zeros(H, device=dev); n = 0; sep = torch.zeros(H, device=dev)
for ch in range(8):
    d = make(50, seed=31000 + ch, p=.5, mode='test', ell=0); B = 50; b = COMB[None].expand(B, -1, -1)
    xh, _ = traj(d['xs'], d['vx'], d['c'], b)
    Rh, _ = render2(xh, d['Y'], d['c'], d['W'], d['p'], d['cue_t'], b[..., 0])
    cons = ((Rh - d['X'][:, None]).abs().amax((-1, -2, -3)) < 5e-4).float().cummin(-1).values
    pr = torch.where(b > .5, d['p'][:, None, None], 1 - d['p'][:, None, None]).prod(-1)
    w = cons * pr[..., None]; w = w / w.sum(1, keepdim=True)
    for i in torch.nonzero(d['ok'] & (d['t1'] + H < L)).flatten().tolist():
        t = d['t1'][i].item() - 1                       # last frame with no ball pixel visible
        for h in range(1, H + 1):
            mu = (w[i, :, t, None, None, None] * Rh[i, :, t + h]).sum(0)
            A[h - 1] += msum(d['X'][i, t + h] - mu); sep[h - 1] += msum(Rh[i, 0, t + h] - Rh[i, 1, t + h])
        n += 1
print('events', n, '(p=0.5, no cue; prediction made at the last frame before any ball pixel is visible)')
for h in range(1, H + 1): print(f'  target = frame t1+{h-1}  (horizon {h}): mean A = {A[h-1].item()/n:7.2f}   |branch0 - branch1|^2 = {sep[h-1].item()/n:7.2f}')
