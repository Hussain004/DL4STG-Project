"""slotx = the slot model (hw4 'slot') + a CONTEXT memory. Motivation (probe_cue.py): the slot model's state holds the cue colour 2 frames after the cue (97% decodable) but not 16 frames after, and its
decoder ignores it. The context memory reads the HUD rows of the feature map directly (no slot-attention competition), has its own GRU cell (width HCX), and sends a message to every object slot before the
slot transformer at every prediction step (zero-initialised, so a warm start from the trained slot model begins as that exact model). It is never decoded to pixels.
State packs [predicted slots (NS*DS), GRU hidden (NS*HG object rows + 1 padded context row), attended object slots (NS*DS)]."""
from hw4 import *

NC = NS + 1                                                             # hidden rows: 4 object slots + the context row (its first HCX entries are used)
HCX = 128


class NetC(NetM):
    def __init__(s):
        super().__init__('slot')
        s.kind = 'slotx'
        s.hud = nn.Sequential(nn.Linear(64 * 3 * 16, 64), nn.GELU(), nn.Linear(64, DS))      # feature-map rows 0-2 (HUD = top 6 px) -> context input
        s.cg = nn.GRUCell(DS, HCX); s.cm = nn.Linear(HCX, DS)
        with torch.no_grad(): s.cm.weight.zero_(); s.cm.bias.zero_()    # message to the object slots starts at 0

    def pred_step(s, x, hp, inp):                                       # x (N,NS,DS), hp (N,NC,HG), inp (N,DS) context input -> next slots, hidden
        N = x.shape[0]
        ho = s.pg(x.reshape(N * NS, DS), hp[:, :NS].reshape(N * NS, HG)).view(N, NS, HG)
        hc = s.cg(inp, hp[:, NS, :HCX])
        return s.ptf(x + s.pu(ho) + s.cm(hc)[:, None]), torch.cat([ho, Fn.pad(hc, (0, HG - HCX))[:, None]], 1)

    def states(s, Z):
        B, Lh, _ = Z.shape
        with torch.autocast('cuda', enabled=False):
            f = Z.float().view(B * Lh, 64, 256)
            ctx = s.hud(f.view(B * Lh, 64, 16, 16)[:, :, :3].flatten(1)).view(B, Lh, DS)
            tok = s.tok(s.tln(f.transpose(1, 2) + s.tpe(s.grid))).view(B, Lh, 256, DS)
            kk, vv = s.sa.kv(tok)
            slots = s.init.expand(B, -1, -1); hp = torch.zeros(B, NC, HG, device=Z.device); out = []
            for t in range(Lh):
                sl = s.sa(slots, kk[:, t], vv[:, t]); q, hp = s.pred_step(sl, hp, ctx[:, t])
                out.append(torch.cat([q.flatten(1), hp.flatten(1), sl.flatten(1)], 1)); slots = q
            return torch.stack(out, 1)

    def loss3(s, X, wk, tt):
        B, Lh = X.shape[:2]
        z, _ = s.enc(X.flatten(0, 1)); St = s.states(z.view(B, Lh, -1))[:, tt].flatten(0, 1)
        P = s.decK(St, []).view(B, len(tt), KH, 3, S, S); tot = 0.
        for h in range(1, KH + 1):
            m = tt + h <= Lh - 1
            tot = tot + (wk[:, m, h - 1].unsqueeze(2) * (P[:, m, h - 1].float() - X[:, tt[m] + h]) ** 2).mean()
        Xt = X[:, tt].flatten(0, 1)
        R = checkpoint(s.sbd, St[:, NS * DS + NC * HG:].float().view(-1, NS, DS), use_reentrant=False)
        fg = Fn.max_pool2d(((Xt[:, 0] - Xt[:, 1]) > .3).float()[:, None], 7, 1, 3)[:, 0]
        return tot / KH + ((1 + 20 * fg)[:, None] * KEEP * (R - Xt) ** 2).mean()

    def decK(s, state, fs):
        N = state.shape[0]; q = state[:, :NS * DS].float().view(N, NS, DS); hp = state[:, NS * DS:NS * DS + NC * HG].float().view(N, NC, HG); out = []; z = torch.zeros(N, DS, device=state.device)
        for h in range(KH):
            out.append(checkpoint(s.sbd, q, use_reentrant=False) if s.training and torch.is_grad_enabled() else s.sbd(q))
            if h < KH - 1:                                              # no new frame: the context GRU gets a zero input and just holds its state
                with torch.autocast('cuda', enabled=False): q, hp = s.pred_step(q, hp, z)
        return torch.stack(out, 1)


def mk5(kind):
    return NetC() if kind == 'slotx' else mk(kind)
