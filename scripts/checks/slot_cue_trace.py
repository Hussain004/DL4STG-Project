"""SEED=1 KIND=slot python3 slot_cue_trace.py -> results3/diagnostics/slot_cue_trace_KIND_sSEED.npz + a printed summary (KIND = slot|gru|ssm; the slot parts need KIND=slot).
Cued test clips (p = .5, cue 32 frames before the reappearance) are run twice: with the cue colour as shown and with it flipped.
  out[j]  : how far the h=8 forecast moves when the cue colour is flipped, j frames after the cue (1 = the whole ball jumps to the other side, 0 = no reaction)
  div[j]  : relative change of the state (flipped vs shown). For the slot model also per slot and part (predicted slots / GRU hidden / attended slots)
  share   : (slot only) share of the 4 tokens that cover the 6x6 cue cell that each slot wins at the cue frame, and one frame earlier (no cue). 1/4 each = no preference"""
import os, numpy as np, torch
torch.cuda.set_per_process_memory_fraction(.25)
from hw4 import *
SEED = int(os.environ.get('SEED', 0)); KIND = os.environ.get('KIND', 'slot'); ELL = 32; CUE_TOK = [0, 1, 16, 17]       # 16x16 token grid, 4 px per token: rows 0-1 x cols 0-1 hold the cue cell
ck = torch.load(f'ckpt3/{KIND}c_s{SEED}.pt'); net = mk(KIND).to(dev); net.load_state_dict(ck['sd']); net.eval(); B = 20; ar = torch.arange(B, device=dev)
def flip(X, ct):                                             # swap yellow <-> blue in the cue cell of the cue frame
    Xf = X.clone(); cell = Xf[ar, ct][:, :, :HUD, :HUD]; new = torch.where((cell[:, 2].mean((1, 2)) < .5)[:, None], BLU[None], YEL[None])
    Xf[ar, ct, :, :HUD, :HUD] = new[:, :, None, None].to(Xf.dtype); return Xf
def states(X):
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        z, fs = net.enc(X.flatten(0, 1)); St = net.states(z.view(B, L, -1)).float()
    return z, St, fs
def slot_att(z, St):                                         # the slot recurrence again, keeping the slot-vs-token assignment of the last attention iteration
    sa = net.sa
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        f = z.float().view(B * L, 64, 256).transpose(1, 2); tok = net.tok(net.tln(f + net.tpe(net.grid))).view(B, L, 256, DS); kk, vv = sa.kv(tok)
        slots = net.init.expand(B, -1, -1); hp = torch.zeros(B, NS, HG, device=dev); asg, out = [], []
        for t in range(L):
            s_ = slots
            for _ in range(sa.iters):
                a0 = torch.softmax(torch.einsum('btd,bsd->bts', kk[:, t], sa.q(sa.ln_s(s_))) / DS ** .5, -1) + 1e-8; a1 = a0 / a0.sum(1, keepdim=True)
                s_ = sa.gru(torch.einsum('bts,btd->bsd', a1, vv[:, t]).flatten(0, 1), s_.flatten(0, 1)).view_as(s_); s_ = s_ + sa.mlp(s_)
            q, hp = net.pred_step(s_, hp); asg.append(a0 / a0.sum(-1, keepdim=True)); out.append(torch.cat([q.flatten(1), hp.flatten(1), s_.flatten(1)], 1)); slots = q
    return torch.stack(asg, 1), torch.stack(out, 1)
def fc(St, fs, t):                                           # h=8 forecast made from the state at frame t (per clip)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        return net.decK(St[ar, t], [q.view(B, L, *q.shape[1:])[ar, t] for q in fs]).float()[:, KH - 1]
ballmap = lambda P: (P[:, 0] - P[:, 1]).clamp(0)[:, HUD:]
slot = KIND.startswith('slot'); parts = dict(predicted=(0, NS * DS, DS), hidden=(NS * DS, NS * (DS + HG), HG), attended=(NS * (DS + HG), NS * (2 * DS + HG), DS))
OUT, DIV, SH, SH0, PD = [], [], [], [], []; err = 0.
for ch in range(8):
    d = make(B, seed=5000 + ch, p=.5, mode='test', ell=ELL); X = d['X']; ct = d['cue_t'].clamp(0); ok = (d['ok'] & (d['cue_t'] >= 0)).cpu()
    if ok.sum() == 0: continue
    z, S1, fs1 = states(X); z2, S2, fs2 = states(flip(X, ct)); full = (d['vis'].sum((-1, -2)).amax(1) * .75).clamp_min(1)
    o, dv, pd = [], [], []
    for j in range(ELL):
        t = (ct + j).clamp(max=L - 1); o.append((ballmap(fc(S1, fs1, t)) - ballmap(fc(S2, fs2, t))).abs().sum((1, 2)) / (2 * full))
        a, b = S1[ar, t], S2[ar, t]
        dv.append(((a - b).norm(dim=1) / a.norm(dim=1)))
        if slot: pd.append(torch.stack([((a[:, lo:hi] - b[:, lo:hi]).view(B, NS, w).norm(dim=2) / a[:, lo:hi].view(B, NS, w).norm(dim=2)) for lo, hi, w in parts.values()], 1))   # (B,3,NS)
    OUT.append(torch.stack(o, 1)[ok].cpu()); DIV.append(torch.stack(dv, 1)[ok].cpu())
    if slot:
        PD.append(torch.stack(pd, 1)[ok].cpu()); asg, mine = slot_att(z, S1); err = max(err, (mine - S1).abs().max().item())
        SH.append(asg[ar, ct][:, CUE_TOK].mean(1)[ok].cpu()); SH0.append(asg[ar, (ct - 1).clamp(0)][:, CUE_TOK].mean(1)[ok].cpu())
out, div = torch.cat(OUT).mean(0).numpy(), torch.cat(DIV).mean(0).numpy(); n = sum(len(o) for o in OUT); J = [0, 2, 8, 16, 24, 28, 31]; r = lambda a, k=2: np.round(a, k)
res = dict(out=out, div=div, n=n)
msg = [f's{SEED} {KIND} n={n} | forecast moves when the cue is flipped (1 = whole ball switches side; only the last 8 frames can show it), j frames after the cue {J}: {r(out[J])}', f'  relative state change {r(div[J])}']
if slot:
    pd = torch.cat(PD).mean(0).numpy(); sh, sh0 = torch.cat(SH).mean(0).numpy(), torch.cat(SH0).mean(0).numpy(); res.update(pd=pd, share=sh, share0=sh0)
    msg += [f'  per-part state change (rows predicted / hidden / attended, cols slots 0..3) at j=0: {r(pd[0])}, j=2: {r(pd[2])}, j=8: {r(pd[8])}', f'  cue-cell tokens won per slot at the cue frame {r(sh)} vs one frame before {r(sh0)} | recurrence check max abs diff {err:.1e}']
os.makedirs('results3/diagnostics', exist_ok=True); np.savez(f'results3/diagnostics/slot_cue_trace_{KIND}_s{SEED}.npz', **res); print('\n'.join(msg))
