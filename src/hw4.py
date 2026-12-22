"""Models 5 and 6 on the same pipeline as hw3 (same encoder front, same loss3 / evaluate3 interface, KH=8 horizons).
  ssm  : 4 Mamba blocks (selective state space) over the frame embeddings; decoder = shared U-Net decoder.
  slot : SAVi-style. 4 slots, slot attention (3 iters) on the 16x16 feature map, per-slot GRU (544) + 1 transformer layer over slots as predictor,
         spatial-broadcast decoder (no U-Net skips). Horizon h = the predictor run h times in latent space without new frames.
The interface the generic code needs: enc(x) -> (z, fs), states(Z) -> (B,L,state), decK(state, fs) -> (N,KH,3,S,S), .first, .core_params(), .hp"""
import math, torch, torch.nn as nn, torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint
from hw3 import *

NS, DS, HG = 4, 128, 544                       # slots, slot dim, per-slot GRU hidden


class MambaBlock(nn.Module):
    def __init__(s, D=256, E=464, N=16, R=16, kc=4):
        super().__init__()
        s.norm = nn.LayerNorm(D); s.inp = nn.Linear(D, 2 * E, bias=False)
        s.conv = nn.Conv1d(E, E, kc, groups=E, padding=kc - 1)
        s.xp = nn.Linear(E, R + 2 * N, bias=False); s.dtp = nn.Linear(R, E)
        s.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1).float()).repeat(E, 1))
        s.Dp = nn.Parameter(torch.ones(E)); s.out = nn.Linear(E, D, bias=False)
        s.R, s.N, s.E = R, N, E
        dt = torch.exp(torch.rand(E) * (math.log(.1) - math.log(1e-3)) + math.log(1e-3))          # Mamba init: softplus(bias) in [1e-3, 0.1]
        with torch.no_grad(): s.dtp.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(s, x):                                                  # x (B,L,D) -> (B,L,D); causal in time
        B, Lh, _ = x.shape
        xi, z = s.inp(s.norm(x)).chunk(2, -1)
        xi = Fn.silu(s.conv(xi.transpose(1, 2))[..., :Lh].transpose(1, 2))
        with torch.autocast('cuda', enabled=False):                     # the scan runs in fp32
            xi = xi.float(); dt, Bm, Cm = s.xp(xi).split([s.R, s.N, s.N], -1)
            dt = Fn.softplus(s.dtp(dt)); A = -torch.exp(s.A_log.float())
            dA = torch.exp(dt[..., None] * A); dBx = dt[..., None] * Bm[:, :, None, :] * xi[..., None]    # (B,L,E,N)
            h = torch.zeros(B, s.E, s.N, device=x.device); ys = []
            for t in range(Lh):                                         # selective scan, plain loop over the 64 frames
                h = dA[:, t] * h + dBx[:, t]; ys.append((h * Cm[:, t, None, :]).sum(-1))
            y = (torch.stack(ys, 1) + xi * s.Dp) * Fn.silu(z.float())
        return x + s.out(y).to(x.dtype)


class SlotAttn(nn.Module):
    def __init__(s, d=DS, iters=3):
        super().__init__()
        s.q = nn.Linear(d, d, bias=False); s.k = nn.Linear(d, d, bias=False); s.v = nn.Linear(d, d, bias=False)
        s.ln_in, s.ln_s = nn.LayerNorm(d), nn.LayerNorm(d); s.gru = nn.GRUCell(d, d)
        s.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)); s.iters = iters

    def kv(s, tok):                                                     # tokens (..,T,d) -> keys, values
        t = s.ln_in(tok); return s.k(t), s.v(t)

    def forward(s, slots, k, v):                                        # slots (B,S,d); k,v (B,T,d)
        d = slots.shape[-1]
        for _ in range(s.iters):
            q = s.q(s.ln_s(slots))
            att = torch.softmax(torch.einsum('btd,bsd->bts', k, q) / d ** .5, -1) + 1e-8      # slots compete for every token
            att = att / att.sum(1, keepdim=True)                                              # weighted mean over tokens
            slots = s.gru(torch.einsum('bts,btd->bsd', att, v).flatten(0, 1), slots.flatten(0, 1)).view_as(slots)
            slots = slots + s.mlp(slots)
        return slots


class NetM(NetK):
    def __init__(s, kind, D=256):
        super().__init__('gru', D)                                      # builds the shared encoder/decoder; the GRU core is dropped below
        del s.gru, s.proj, s.gn
        s.kind, s.K, s.first = kind, None, 0
        s.hp = dict(lr=1e-3, warm=300, clip=1., stride=2)               # training settings used by train4.py
        if kind == 'ssm':
            s.blocks = nn.ModuleList([MambaBlock(D) for _ in range(4)]); s.norm = nn.LayerNorm(D)
        else:                                                           # slot model
            del s.efc, s.dfc
            s.e = nn.ModuleList([s.e[0], s.e[1]])                       # conv layers 1-2 -> 16x16x64 feature map
            g = torch.arange(16, device=dev).float() / 15
            gy, gx = torch.meshgrid(g, g, indexing='ij'); s.register_buffer('grid', torch.stack([gx, gy, 1 - gx, 1 - gy], -1).view(256, 4))
            g8 = torch.arange(8, device=dev).float() / 7
            gy, gx = torch.meshgrid(g8, g8, indexing='ij'); s.register_buffer('grid8', torch.stack([gx, gy, 1 - gx, 1 - gy], -1).view(64, 4))
            s.tpe = nn.Linear(4, 64); s.tln = nn.LayerNorm(64)
            s.tok = nn.Sequential(nn.Linear(64, DS), nn.GELU(), nn.Linear(DS, DS))
            s.sa = SlotAttn(); s.init = nn.Parameter(torch.randn(NS, DS) * .5)
            s.pg = nn.GRUCell(DS, HG); s.pu = nn.Linear(HG, DS)
            s.ptf = nn.TransformerEncoderLayer(DS, 4, 256, 0., 'gelu', batch_first=True, norm_first=True)
            s.d = nn.ModuleList([nn.ConvTranspose2d(DS, 32, 4, 2, 1), nn.ConvTranspose2d(32, 16, 4, 2, 1),
                                 nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.Conv2d(8, 4, 1), nn.Linear(4, DS)])      # spatial-broadcast decoder (+ its position embedding)
            s.hp = dict(lr=4e-4, warm=1000, clip=.05, stride=4)         # SAVi-like (report: 2e-4 / 2500 warm-up did not leave the mean-image stage in 1500 steps)

    # ---- encoder front -------------------------------------------------------------
    def enc(s, x):
        if s.kind == 'ssm': return super().enc(x)
        return s.e[1](s.e[0](x)).flatten(1), []                         # (N, 64*16*16): no skips for the slot model

    # ---- memory --------------------------------------------------------------------
    def pred_step(s, x, hp):                                            # predictor: slots (N,S,d), hidden (N,S,HG) -> next slots, hidden
        N = x.shape[0]
        hp = s.pg(x.reshape(N * NS, DS), hp.reshape(N * NS, HG)).view(N, NS, HG)
        return s.ptf(x + s.pu(hp)), hp

    def states(s, Z):
        if s.kind == 'ssm':
            for b in s.blocks: Z = b(Z)
            return s.norm(Z)
        B, Lh, _ = Z.shape
        with torch.autocast('cuda', enabled=False):                     # the whole slot recurrence runs in fp32
            f = Z.float().view(B * Lh, 64, 256).transpose(1, 2)
            tok = s.tok(s.tln(f + s.tpe(s.grid))).view(B, Lh, 256, DS)
            kk, vv = s.sa.kv(tok)
            slots = s.init.expand(B, -1, -1); hp = torch.zeros(B, NS, HG, device=Z.device); out = []
            for t in range(Lh):
                sl = s.sa(slots, kk[:, t], vv[:, t]); q, hp = s.pred_step(sl, hp)      # attended slots for frame t -> predicted slots for t+1
                out.append(torch.cat([q.flatten(1), hp.flatten(1), sl.flatten(1)], 1)); slots = q
            return torch.stack(out, 1)                                  # (B,L,S*(d+HG+d)): predicted slots, GRU state, attended slots

    def loss3(s, X, wk, tt):
        if s.kind == 'ssm': return super().loss3(X, wk, tt)
        B, Lh = X.shape[:2]
        z, _ = s.enc(X.flatten(0, 1)); St = s.states(z.view(B, Lh, -1))[:, tt].flatten(0, 1)
        P = s.decK(St, []).view(B, len(tt), KH, 3, S, S); tot = 0.
        for h in range(1, KH + 1):
            m = tt + h <= Lh - 1
            tot = tot + (wk[:, m, h - 1].unsqueeze(2) * (P[:, m, h - 1].float() - X[:, tt[m] + h]) ** 2).mean()
        Xt = X[:, tt].flatten(0, 1)                                     # auxiliary (as in SAVi): rebuild the frame just seen from the attended slots
        R = checkpoint(s.sbd, St[:, NS * (DS + HG):].float().view(-1, NS, DS), use_reentrant=False)
        fg = Fn.max_pool2d(((Xt[:, 0] - Xt[:, 1]) > .3).float()[:, None], 7, 1, 3)[:, 0]          # ball pixels (red minus green)
        keep = 1. if s.kind == 'slotu' else KEEP                       # slotu = ablation: the reconstruction loss also sees the cue cell
        return tot / KH + ((1 + 20 * fg)[:, None] * keep * (R - Xt) ** 2).mean()

    # ---- decoder -------------------------------------------------------------------
    def sbd(s, q):                                                      # q (N,S,d) -> frame (N,3,S,S)
        N = q.shape[0]
        x = q.reshape(N * NS, DS)[:, :, None, None] + s.d[4](s.grid8).t().reshape(1, DS, 8, 8)
        for l in s.d[:3]: x = Fn.gelu(l(x))
        with torch.autocast('cuda', enabled=False):
            o = s.d[3](x.float()).view(N, NS, 4, S, S)
            return (torch.softmax(o[:, :, 3:], 1) * torch.sigmoid(o[:, :, :3])).sum(1)

    def decK(s, state, fs):
        if s.kind == 'ssm': return super().decK(state, fs)
        N = state.shape[0]; q = state[:, :NS * DS].float().view(N, NS, DS); hp = state[:, NS * DS:NS * (DS + HG)].float().view(N, NS, HG); out = []
        for h in range(KH):
            out.append(checkpoint(s.sbd, q, use_reentrant=False) if s.training and torch.is_grad_enabled() else s.sbd(q))
            if h < KH - 1:                                              # horizon h+1: predictor again, no new frame (fp32)
                with torch.autocast('cuda', enabled=False): q, hp = s.pred_step(q, hp)
        return torch.stack(out, 1)


def mk(kind):
    return NetM(kind) if kind in ('ssm', 'slot', 'slotu') else NetK(kind)
