"""python3 scripts/main/evaluate4.py CKPT [quick]  -> results3/NAME.npz   (same output as evaluate3.py, but builds the net with hw4.mk so ssm / slot load too)"""
import sys, os, numpy as np, torch
import evaluate3
from evaluate3 import run, PS, KH
from hw4 import mk, dev

if __name__ == '__main__':
    ck = torch.load(sys.argv[1]); kind = ck.get('kind') or os.path.basename(sys.argv[1]).split('_')[0].rstrip('c')
    net = mk(kind).to(dev); net.load_state_dict(ck['sd']); net.eval()
    tag = os.path.basename(sys.argv[1]).split('.')[0] + ('_quick' if len(sys.argv) > 2 else ''); os.makedirs('results3', exist_ok=True)
    ev, cl = run(net, quick=len(sys.argv) > 2)
    np.savez(f'results3/{tag}.npz', events=ev, clips=cl)
    g = ev[(ev[:, 5] > 0) & (ev[:, 4] >= 16)]
    print(tag, 'events', len(g), '| F on visible frames (h=1)', cl[:, 4].mean().round(4))
    for p in PS:
        s = g[g[:, 0] == p]; fmt = lambda c: ' '.join(f'{v:6.2f}' for v in s[:, c:c + KH].mean(0))
        print(f'  p={p} n={len(s)}\n    A  h=1..{KH}: {fmt(6)}\n    F  h=1..{KH}: {fmt(6 + KH)}\n    tot      : {fmt(6 + 2 * KH)}')
