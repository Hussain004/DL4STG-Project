"""python3 scripts/plot/export_drive_clips.py -> drive_data_s0.npz   (needs the checkpoints, so run it on the GPU box; SEEDK=1 for another seed, VERIFY=1 to test the shared code first)
Clips for the driving video. Same planner inputs as evaluate_drive.py (it calls the same drive_batch), so the bars on screen ARE the saved numbers.
Each scene scans test clips and keeps the ones whose decisions equal the TYPICAL pattern of that condition (oracle, GRU, TF-full, SSM, TF-16, TF-8, Slot), so no clip shows a freak outcome.
  E : p = .5, no cue, the pedestrian goes on      -> everyone yields (the oracle too: it cannot know)
  A : p = .5, no cue, the pedestrian turns back   -> everyone yields (a needless stop that nobody can avoid)
  D : p = .5, cue 24 frames before the reappearance, the pedestrian turns back -> oracle, GRU, TF-full, SSM go; TF-16, TF-8, Slot yield (cue forgotten or ignored)
Per kept clip j of scene N (prefix N<j>_): X true frames, meta, x, y, xh (hypothesis paths), far/near (7 planners x 8 horizons, in balls), yl (7 decisions), MU / P_<kind> (the 8 forecast frames made at t*)."""
import os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, f'{HERE}/../main', f'{HERE}/../../src']        # works in the repo layout and in the old flat layout
os.chdir(HERE if os.path.exists(f'{HERE}/ckpt3') else os.path.abspath(f'{HERE}/../..'))
from hw4 import *
from evaluate_drive import drive_batch
from evaluate3 import CONDS, BS

TAU, SEEDK, KEEPN = .25, int(os.environ.get('SEEDK', 0)), 3
KINDS = ['gru', 'tfull', 'ssm', 't16', 't8', 'slot']
SCEN = dict(E=dict(ell=0, go=1, yl=[1, 1, 1, 1, 1, 1, 1]), A=dict(ell=0, go=0, yl=[1, 1, 1, 1, 1, 1, 1]), D=dict(ell=24, go=0, yl=[0, 0, 0, 0, 1, 1, 1]))
u8 = lambda a: (a.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
nets = {}
for k in KINDS:
    ck = torch.load(f'ckpt3/{k}c_s{SEEDK}.pt'); n = mk(k).to(dev); n.load_state_dict(ck['sd']); n.eval(); nets[k] = n
if os.environ.get('VERIFY'):                                          # the refactored drive_batch must give the rows that evaluate_drive.py saved
    d = make(BS, seed=1_000_000, p=PS[0], mode='test', ell=CONDS[0]); ref = np.load('results3/drive/gruc_s0.npz')['events'][:BS]
    r = drive_batch(nets['gru'], d); cols = r['cols'].cpu().numpy()
    print('VERIFY max |cols diff|', np.abs(ref[:, 9:] - cols).max(), '| max |A8 diff|', np.abs(ref[:, 7] - r['A8'].cpu().numpy()).max(), '| max |F8 diff|', np.abs(ref[:, 8] - r['F8'].cpu().numpy()).max()); sys.exit()
out = {}
for name, sc in SCEN.items():
    kept, scanned = 0, 0
    for i in range(80):
        d = make(BS, seed=424_242 + 97 * i, p=.5, mode='test', ell=sc['ell']); R = {k: drive_batch(nets[k], d) for k in KINDS}; r0 = R['gru']
        far = torch.stack([r0['cols'][:, 0:KH]] + [R[k]['cols'][:, 4 * KH:5 * KH] for k in KINDS], 1)          # (B, 7, KH): mu* then the six models
        near = torch.stack([r0['cols'][:, KH:2 * KH]] + [R[k]['cols'][:, 5 * KH:6 * KH] for k in KINDS], 1)
        yl = (far.amax(2) >= TAU).long()                                                                         # (B, 7)
        fy, ny = r0['cols'][:, 2 * KH:3 * KH].amax(1), r0['cols'][:, 3 * KH:4 * KH].amax(1)                       # true far / near mass over the 8 frames after t*
        ok = r0['good'] & d['ok'] & (d['T'] >= 22) & (d['th'] >= 12) & (d['t1'] >= 30) & (d['t1'] <= 52) & (d['ncross'] == 1) & (r0['go'] == sc['go']) & (yl == torch.tensor(sc['yl'], device=dev)).all(1)
        ok &= (fy >= .8) if sc['go'] else ((ny >= .8) & (fy <= .1))                                               # the outcome is clearly visible within 8 frames
        if sc['ell']: ok &= (d['cue_t'] >= d['th'] + 2) & (d['t1'] - d['cue_t'] == sc['ell'])                      # the cue comes while the pedestrian is hidden
        scanned += int(r0['good'].sum()); typ = (yl == torch.tensor(sc['yl'], device=dev)).all(1)
        print(name, 'batch', i, 'valid', int(r0['good'].sum()), 'typical pattern', int((typ & r0['good'] & (r0['go'] == sc['go'])).sum()), 'kept so far', kept, flush=True)
        for j in ok.nonzero().flatten().tolist():
            if kept >= KEEPN: break
            pre = f'{name}{kept}_'; dj = {k: (v[j:j + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == BS else v) for k, v in d.items()}
            t = int(r0['i'][j]); xh, _ = traj(dj['xs'], dj['vx'], dj['c'], COMB[None])
            out[pre + 'X'] = u8(d['X'][j]); out[pre + 'MU'] = u8(R['gru']['mu'][j]); out[pre + 'x'] = d['x'][j].cpu().numpy(); out[pre + 'y'] = d['Y'][j].cpu().numpy(); out[pre + 'xh'] = xh[0].cpu().numpy()
            for k in KINDS: out[pre + 'P_' + k] = u8(R[k]['P'][j])
            out[pre + 'far'] = far[j].cpu().numpy(); out[pre + 'near'] = near[j].cpu().numpy(); out[pre + 'yl'] = yl[j].cpu().numpy()
            out[pre + 'meta'] = np.array([float(d['p'][j]), float(d['c'][j]), float(d['W'][j]), float(d['th'][j]), float(d['t1'][j]), float(d['T'][j]), float(d['cue_t'][j]), float(d['b'][j, 0]), float(d['ncross'][j]), t])
            print('  KEEP', pre, 'p', float(d['p'][j]), 'c', round(float(d['c'][j]), 1), 'W', round(float(d['W'][j]), 1), 'th', int(d['th'][j]), 't1', int(d['t1'][j]), 'cue', int(d['cue_t'][j]), 'goes_on', int(r0['go'][j]),
                  'max far mass per planner', np.round(far[j].amax(1).cpu().numpy(), 2).tolist(), 'true far/near', round(float(fy[j]), 2), round(float(ny[j]), 2), flush=True); kept += 1
        if kept >= KEEPN: break
    print(name, 'scanned valid events', scanned, 'kept', kept)
np.savez_compressed(f'drive_data_s{SEEDK}.npz', **out); print('saved', f'drive_data_s{SEEDK}.npz', len(out), 'arrays')
