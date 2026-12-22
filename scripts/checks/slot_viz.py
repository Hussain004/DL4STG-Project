"""python3 scripts/checks/slot_viz.py CKPT KIND -> slot_viz.npz : truth vs prediction at horizons 1 and 4 on visible-ball frames"""
import sys, numpy as np, torch
torch.cuda.set_per_process_memory_fraction(.3)
from hw4 import *
ck = torch.load(sys.argv[1]); net = mk(sys.argv[2]).to(dev); net.load_state_dict(ck['sd']); net.eval()
B = 4; d = make(B, seed=11, p=0., mode='test'); X = d['X']; ar = torch.arange(B, device=dev); t = 30
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    z, fs = net.enc(X.flatten(0, 1)); St = net.states(z.view(B, L, -1)); P = net.decK(St[:, t], [q.view(B, L, *q.shape[1:])[:, t] for q in fs]).float()
msum = lambda a: (a ** 2 * KEEP).sum((-1, -2, -3))
print('F-like error vs truth at h=1,4 (p=0, so truth = mu*):', [round(msum(P[:, h - 1] - X[:, t + h]).mean().item(), 1) for h in (1, 4)],
      ' | ball-less prediction would cost about', round(msum(torch.where(d['vis'][:, t + 1, None].expand(-1, 3, -1, -1) > 0, BG.view(1, 3, 1, 1), X[:, t + 1])  - X[:, t + 1]).mean().item(), 1))
np.savez('slot_viz.npz', truth1=X[:, t + 1].cpu().numpy(), pred1=P[:, 0].cpu().numpy(), truth4=X[:, t + 4].cpu().numpy(), pred4=P[:, 3].cpu().numpy(), last=X[:, t].cpu().numpy())
