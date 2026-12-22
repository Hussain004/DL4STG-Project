"""H3 ablation from the proposal: the one-ball GRU trained without its deepest skip connection.
NetNS = NetK whose decoder gets no fs[3] (the 4x4 features of the last true frame); d[0] has 256 input channels instead of 512.
All other weights start exactly as in gruc_s{seed} (the full NetK is built first, then d[0] is replaced), so each seed is paired with gruc_s{seed}.
A plain NetK cannot load these checkpoints (shape mismatch), so a forgotten patch fails loudly.
python3 scripts/main/skipnet.py SCRIPT ARGS...   runs SCRIPT (evaluate3.py, evaluate_rollout.py, ...) with NetK replaced by NetNS.
python3 scripts/main/skipnet.py check             self-check on CPU (CPU=1 PYTHONPATH=src:scripts/main)"""
import os, sys
if os.environ.get('CPU'):                                          # load hw.py with dev = 'cpu' (same trick as train_ss.py)
    import importlib.util, types
    _o = importlib.util.find_spec('hw').origin; _m = types.ModuleType('hw'); _m.__file__ = _o
    exec(compile(open(_o).read().replace("dev = 'cuda'", "dev = 'cpu'"), _o, 'exec'), _m.__dict__); sys.modules['hw'] = _m
import runpy, torch, torch.nn as nn
import hw3
from hw3 import NetK, dev


class NetNS(NetK):
    def __init__(s, kind, D=256):
        assert kind == 'gru', 'the skip ablation is for the GRU only'
        super().__init__(kind, D)
        s.d[0] = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.GELU())

    def dec(s, state, fs):                                  # NetK.dec without fs[3]
        h = torch.cat([s.d[0](s.dfc(state).view(-1, 256, 4, 4)), fs[2]], 1)
        h = torch.cat([s.d[1](h), fs[1]], 1); h = torch.cat([s.d[2](h), fs[0]], 1)
        with torch.autocast('cuda', enabled=False): return torch.sigmoid(s.d[3](h.float()))


def check():
    torch.manual_seed(3); a = NetK('gru'); torch.manual_seed(3); b = NetNS('gru')
    sa, sb = a.state_dict(), b.state_dict()
    diff = sorted(k for k in sa if k not in sb or sa[k].shape != sb[k].shape or not torch.equal(sa[k], sb[k]))
    assert diff == ['d.0.0.bias', 'd.0.0.weight'], diff                      # pairing: only d[0] differs
    x = torch.rand(5, 3, 64, 64); z, fs = b.enc(x); st = torch.randn(5, 256)
    o1 = b.dec(st, fs); fs2 = list(fs); fs2[3] = torch.randn_like(fs[3]) * 9
    assert torch.equal(o1, b.dec(st, fs2)), 'output must not depend on fs[3]'
    fs3 = list(fs); fs3[2] = torch.randn_like(fs[2]); assert not torch.equal(o1, b.dec(st, fs3)), 'fs[2] must still matter'
    assert not torch.equal(a.dec(st, fs), a.dec(st, fs2)), 'control: the full NetK does use fs[3]'
    try: NetK('gru').load_state_dict(b.state_dict()); raise SystemExit('a plain NetK must refuse these weights')
    except RuntimeError: pass
    print('check ok: only d[0] differs from NetK, dec ignores fs[3], uses fs[2], plain NetK refuses the weights; core params', a.core_params(), b.core_params())


if __name__ == '__main__':
    if sys.argv[1] == 'check': check(); sys.exit()
    import hw4
    hw3.NetK = NetNS; hw4.NetK = NetNS                       # evaluate3 / evaluate_rollout / hw4.mk build their nets from these names
    sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')
