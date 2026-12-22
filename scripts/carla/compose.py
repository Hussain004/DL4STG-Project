"""python3 scripts/carla/compose.py PREFIX PLAN.npz EP PLANNERS [--shown NAME] [--title TEXT]     (local; needs ffmpeg and Pillow)
Builds PREFIX_final.mp4 (2560 x 1440, 60 fps, Google Sans; the layout is written in 1920 x 1080 units and drawn K = 4/3 larger) from the two camera videos and the state file that video.py wrote:
  top left     the driver's view from the hood of the ego car, with speed and a BRAKE label
  top right    the fixed top view, and below it the frame the models read (the toy frame of that moment, held between the 10 Hz frames, never interpolated)
  bottom       (white) a timeline: when the pedestrian is hidden or in the car's path, and when each planner brakes (latched command, the rule of replay.py),
               then what each planner did in this episode (from OUT)
--card SECONDS writes PREFIX_card.mp4 instead: the closing card with each planner's rates over all episodes at p = .5 (models: mean over three seeds)
PLANNERS is a comma list of plan.npz keys, for example vis,mu,s_gruc_s0,s_t8c_s0. --shown names the planner whose commands drove the car in the video.
--still SECONDS writes PREFIX_still.png of that moment instead of the video (a quick layout check)."""
import os, re, sys, subprocess, argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import scene as sc

FONTS = os.path.abspath(os.path.join(HERE, '..', '..', 'presentation', 'final', 'fonts'))
INK, PAPER, BLUE, ORANGE, GREY = (22, 26, 34), (246, 247, 249), (26, 115, 232), (237, 129, 0), (120, 128, 140)
LABEL = {'vis': 'looks only', 'mu': 'oracle (exact forecast)', 'true': 'clairvoyant', 'never': 'no braking'}
W, H, FPS, K = 1920, 1080, 60, 4 / 3                    # layout units; the output frame is W*K x H*K
KW, KH = round(W * K), round(H * K)


def font(sz, w='Medium'): return ImageFont.truetype(os.path.join(FONTS, f'GoogleSans-{w}.ttf'), round(sz * K))


class Draw:
    """ImageDraw that takes layout units (1920 x 1080) and draws K times larger, so text and shapes are rendered at the output resolution."""
    def __init__(self, im): self.d = ImageDraw.Draw(im)
    def text(self, xy, t, font, fill, anchor=None): self.d.text((xy[0] * K, xy[1] * K), t, font=font, fill=fill, anchor=anchor)
    def textlength(self, t, font): return self.d.textlength(t, font=font) / K
    def textbbox(self, xy, t, font): return tuple(v / K for v in self.d.textbbox(xy, t, font=font))
    def rectangle(self, b, fill): self.d.rectangle(tuple(v * K for v in b), fill=fill)
    def rounded_rectangle(self, b, r, fill): self.d.rounded_rectangle(tuple(v * K for v in b), r * K, fill=fill)
    def line(self, b, fill, width): self.d.line(tuple(v * K for v in b), fill=fill, width=round(width * K))


def vsize(path):
    w, h = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path]).decode().strip().split(','); return int(w), int(h)


def name(k):
    import re
    if k in LABEL: return LABEL[k]
    m = re.match(r's_(\w+?)c?_s(\d+)$', k); kinds = dict(gru='GRU', tfull='TF-full', ssm='SSM', t16='TF-16', t8='TF-8', slot='Slot', gruss='GRU + sched. sampling')
    return f'{kinds.get(m.group(1), m.group(1))} (seed {m.group(2)})' if m else k


def frames(path, w, h, ss=0.):
    p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-ss', f'{ss:.4f}', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE); n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def toy(x, y, c, fi, size=round(340 * K)):
    """The toy frame at toy frame index fi as an RGB image (ball hidden behind the strip), upscaled."""
    S = sc.S; f = np.zeros((S, S, 3)); f[:] = (.08, .08, .12); cols = np.arange(S) + .5
    px, py = x[fi], y[fi]; yy, xx = np.mgrid[0:S, 0:S] + .5; cov = np.clip(sc.R + .5 - np.hypot(xx - px, yy - py), 0, 1)[..., None]
    f = f * (1 - cov) + np.array([1., .25, .25]) * cov
    strip = np.clip(np.minimum(np.arange(S) + 1, c + sc.W_PX / 2) - np.maximum(np.arange(S), c - sc.W_PX / 2), 0, 1)[None, :, None]
    f = f * (1 - strip) + np.array([.55, .55, .58]) * strip
    xl = sc.x_lane(c); band = np.abs(cols - xl) <= sc.BAND; f[sc.HUD:, band] = f[sc.HUD:, band] * .8 + np.array([.1, .3, .9]) * .2
    return Image.fromarray((f.clip(0, 1) * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)


RED, WHITE, LINE, TRACK, HID, SOFT = (214, 48, 49), (255, 255, 255), (214, 219, 227), (232, 235, 240), (150, 157, 168), (233, 241, 253)
GOOD, BAD, PLAIN, FAINT = ((219, 241, 224), (20, 108, 48)), ((253, 233, 208), (140, 72, 0)), (TRACK, INK), (184, 190, 200)      # (chip fill, chip text); FAINT: a 0% on the card
SHORT = {'vis': ('Looks only', 'current frame only'), 'mu': ('Oracle', 'exact forecast'), 'true': ('Clairvoyant', 'knows the future'), 'never': ('No braking', 'baseline')}
KINDS = dict(gru='GRU', tfull='TF-full', ssm='SSM', t16='TF-16', t8='TF-8', slot='Slot', gruss='GRU + sched. sampling')


def short(k):
    if k in SHORT: return SHORT[k]
    m = re.match(r's_(\w+?)c?_s(\d+)$', k); return (KINDS.get(m.group(1), m.group(1)), 'memory model')


def outcome(R, cols, pl, ep, k, go, over):
    """What planner k did in episode ep, as (text, colour). Delay is measured against the car that never brakes.
    over: {planner: {column: value}} from the 60 Hz video runs of this episode. They replace the 20 Hz numbers, so the text matches what the videos show."""
    c = {n: j for j, n in enumerate(cols)}

    def row(q, src):
        r_ = R[(R[:, 0] == ep) & (R[:, 1] == pl.index(q))][0].copy()
        for n_, v_ in (over.get(q, {}) if src else {}).items(): r_[c[n_]] = v_
        return r_
    src = k in over; r = row(k, src)                                              # the delay reference comes from the same kind of run (60 Hz video or 20 Hz)
    if r[c['collided']]: return f'hits at {r[c["v_impact"]] * 3.6:.0f} km/h', (RED, WHITE)
    if go: return (f'stops {r[c["min_gap"]]:.1f} m short', GOOD) if r[c['stopped']] else ('passes safely', GOOD)
    d = r[c['t_pass']] - row('never', src)[c['t_pass']]
    if r[c['stopped']]: return f'stops needlessly, +{d:.1f} s', BAD
    if r[c['braked_frames']]: return f'slows to {r[c["v_min"]] * 3.6:.0f} km/h, +{d:.1f} s', PLAIN
    return 'drives on, no delay', GOOD


def rates(R, cols, pl, P, k, p=.5):
    """(% of go-on episodes with a hit, % of turn-back episodes with a stop) at this p; a model key is pooled over its three seeds (mean of the seed rates)."""
    c = {n: j for j, n in enumerate(cols)}; keys = [re.sub(r'_s\d+$', f'_s{s}', k) for s in range(3)] if k.startswith('s_') else [k]
    eps = np.where(np.isclose(P['p'], p))[0]; go = P['go']; hit, stop = [], []
    for q in keys:
        r = R[R[:, 1] == pl.index(q)]; r = r[np.isin(r[:, 0], eps)]; g = go[r[:, 0].astype(int)] == 1
        hit.append(100 * r[g, c['collided']].mean()); stop.append(100 * r[~g, c['stopped']].mean())
    return float(np.mean(hit)), float(np.mean(stop))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('prefix'); ap.add_argument('plan'); ap.add_argument('ep', type=int); ap.add_argument('planners'); ap.add_argument('--shown', default='')
    ap.add_argument('--title', default='CARLA: a pedestrian behind a parked van'); ap.add_argument('--out', default=os.path.join(HERE, '..', '..', 'results3', 'carla_out_street2.npz'))
    ap.add_argument('--still', type=float, default=None); ap.add_argument('--card', type=float, default=0.)
    ap.add_argument('--video', action='append', default=[], help='PLANNER:col=v,col=v  the result of a video run of this episode (printed by make_video.py), repeatable')
    a = ap.parse_args(); over = {s.split(':')[0]: {kv.split('=')[0]: float(kv.split('=')[1]) for kv in s.split(':')[1].split(',')} for s in a.video}
    P = np.load(a.plan); i = a.ep; names = a.planners.split(','); S_ = np.load(f'{a.prefix}_state.npz'); st = S_['state']; n = len(st); t_hit = float(S_['t_hit']) if 't_hit' in S_ else np.nan
    x, y, c, ta, go = P['x'][i], P['y'][i], float(P['c'][i]), int(P['t_a'][i]), int(P['go'][i])
    sd = {k: np.maximum(P['vis'][i], P[k][i]) if k not in ('vis', 'never') else P['vis'][i] for k in names}; cmd = {k: sc.latch(sd[k] >= sc.TAU) for k in names}
    O = np.load(a.out); R, cols, pl = O['rows'], list(O['cols']), list(O['planners'])
    if a.card: return card(a, R, cols, pl, P, names)
    T_END = n / FPS; k0 = 0 if a.still is None else max(int(round(a.still * FPS)) - 1, 0)
    fd, ft = [frames(f'{a.prefix}_{v}.mp4', *vsize(f'{a.prefix}_{v}.mp4'), k0 / FPS) for v in ('driver', 'top')]
    if a.still is None:
        out = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{KW}x{KH}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'slow',
                                '-crf', '12', '-pix_fmt', 'yuv420p', f'{a.prefix}_final.mp4'], stdin=subprocess.PIPE)
    # bottom panel geometry: planner | timeline | what that planner does in this episode
    X0, X1, XO = 440, 1430, 1462
    RH, Y0 = 49, 800; rows = ['ped'] + names; ry = {k: Y0 + RH * j for j, k in enumerate(rows)}; YB = Y0 + RH * len(rows)
    tx = lambda t: X0 + (X1 - X0) * min(t, T_END) / T_END
    f_b, f_l = font(30, 'SemiBold'), font(22); f_t, f_n, f_s, f_h, f_o = font(30, 'SemiBold'), font(23, 'SemiBold'), font(17, 'Regular'), font(19, 'SemiBold'), font(21, 'SemiBold')
    hid = np.abs(x - c) <= sc.W_PX / 2; path = np.abs(x - sc.x_lane(c)) <= sc.BAND             # pedestrian state per toy frame (centre behind the van / inside the conflict band)
    def seg(q): return (tx(q * sc.DT), tx((q + 1) * sc.DT if q < sc.L - 1 else T_END))       # the last toy frame holds to the end, as in replay.py

    # static part of the panel, drawn once
    base = Image.new('RGB', (KW, KH - round(720 * K)), WHITE); d0 = Draw(base); oy = 720; Y = lambda v: v - oy
    d0.text((24, Y(750)), a.title, font=f_t, fill=INK, anchor='lm')
    d0.text((W - 28, Y(750)), 'memory models here: seed 0', font=f_s, fill=GREY, anchor='rm')
    d0.text((XO, Y(Y0 - 16)), 'If it drove, in this episode', font=f_h, fill=INK, anchor='lm')
    for k in rows:
        yy = ry[k]; cy = yy + RH / 2 - 1
        if k == a.shown: d0.rectangle((12, Y(yy), W - 12, Y(yy + RH - 2)), fill=SOFT); d0.rectangle((12, Y(yy), 18, Y(yy + RH - 2)), fill=BLUE)
        nm, sub = ('Pedestrian', 'goes on' if go else 'turns back') if k == 'ped' else short(k)
        d0.text((32, Y(cy - 9)), nm, font=f_n, fill=INK, anchor='lm'); d0.text((32, Y(cy + 13)), sub, font=f_s, fill=GREY, anchor='lm')
        if k == a.shown:
            tw = d0.textlength('drives this car', font=f_s) + 24; px_ = X0 - 24 - tw
            d0.rounded_rectangle((px_, Y(cy - 13), px_ + tw, Y(cy + 13)), 13, fill=BLUE); d0.text((px_ + tw / 2, Y(cy)), 'drives this car', font=f_s, fill=WHITE, anchor='mm')
        d0.rounded_rectangle((X0, Y(cy - 11), X1, Y(cy + 11)), 5, fill=TRACK)
        if k == 'ped': d0.text((XO, Y(cy)), 'walks into the car\'s path' if go else 'turns back before the path', font=f_o, fill=INK, anchor='lm'); continue
        txt, (bg, fg) = outcome(R, cols, pl, i, k, go, over); tw = d0.textlength(txt, font=f_o)
        d0.rounded_rectangle((XO, Y(cy - 17), XO + tw + 32, Y(cy + 17)), 17, fill=bg); d0.text((XO + 16, Y(cy)), txt, font=f_o, fill=fg, anchor='lm')
    for s in range(int(T_END) + 1):
        d0.line((tx(s), Y(YB - 4), tx(s), Y(YB + 4)), fill=GREY, width=2); w_ = d0.textlength(str(s), font=f_s); d0.text((tx(s) - w_ / 2, Y(YB + 5)), str(s), font=f_s, fill=GREY)
    d0.text((X0 - 92, Y(YB + 5)), 'time (s)', font=f_s, fill=GREY)
    xa = tx(ta * sc.DT); lab = 'car would reach the van here without braking'; lw = d0.textlength(lab, font=f_s)
    for yy in range(Y0 - 4, YB - 6, 10): d0.line((xa, Y(yy), xa, Y(min(yy + 5, YB - 6))), fill=GREY, width=2)
    d0.text((xa + 8 if xa + 8 + lw <= X1 else xa - 8 - lw, Y(Y0 - 26)), lab, font=f_s, fill=GREY)                   # beside the line, never across it
    d0.line((0, 0, W, 0), fill=LINE, width=2)

    for k in range(k0, n if a.still is None else k0 + 1):
        try: d, tp = next(fd), next(ft)
        except StopIteration: break
        t = (k + 1) / FPS; fi = min(int(t / sc.DT), sc.L - 1)
        im = Image.new('RGB', (KW, KH), INK); dr = Draw(im); xr = round(1280 * K)                  # driver's view | top view, both scaled down from the camera size
        im.paste(Image.fromarray(d).resize((xr, round(720 * K)), Image.LANCZOS), (0, 0)); im.paste(Image.fromarray(tp).resize((KW - xr, round(360 * K)), Image.LANCZOS), (xr, 0))
        im.paste(toy(x, y, c, fi), (round((1280 + 150) * K), round(372 * K)))
        spd = st[k, 3] * 3.6; br = st[k, 4] > .5
        for j_, (txt_, bg_, fg_) in enumerate([(f'{spd:.0f} km/h', INK, PAPER)] + ([('BRAKE', ORANGE, INK)] if br else []) + ([('HIT', RED, WHITE)] if t >= t_hit else [])):     # boxes sized to their text
            x_ = 24 if j_ == 0 else bx_ + 12; l_, t_, r_, b_ = dr.textbbox((0, 0), '00 km/h' if j_ == 0 else txt_, font=f_b); bx_ = x_ + (r_ - l_) + 28
            dr.rounded_rectangle((x_, 24, bx_, 24 + (b_ - t_) + 24), 10, fill=bg_); dr.text((bx_ - 14 - dr.textlength(txt_, font=f_b) if j_ == 0 else x_ + 14 - l_, 24 + 12 - t_), txt_, font=f_b, fill=fg_)   # speed right-aligned
        dr.text((1280 + 14, 372), 'what the model reads', font=f_l, fill=PAPER); dr.text((1280 + 14, 402), f'{t:4.1f} s', font=f_l, fill=GREY)
        dr.text((1280 + 14, 8), 'top view', font=f_l, fill=PAPER)
        im.paste(base, (0, round(720 * K)))
        for q in range(sc.L):                                                                   # revealed up to the current time
            a_, b_ = seg(q); b_ = min(b_, tx(t))
            if a_ >= b_: break
            yy = ry['ped']
            if path[q] or hid[q]: dr.rectangle((a_, yy + RH / 2 - 12, b_, yy + RH / 2 + 10), fill=RED if path[q] else HID)
            for nm in names:
                if cmd[nm][q]: dr.rectangle((a_, ry[nm] + RH / 2 - 12, b_, ry[nm] + RH / 2 + 10), fill=ORANGE)
        for q0, q1, lab, mask in [(q0, q1, lab, m) for lab, m in (('hidden', hid & ~path), ("in the car's path", path)) for q0, q1 in runs(m)]:
            a_, b_ = seg(q0)[0], min(seg(q1)[1], tx(t))
            if dr.textlength(lab, font=f_s) + 12 < b_ - a_: dr.text(((a_ + b_) / 2, ry['ped'] + RH / 2 - 1), lab, font=f_s, fill=WHITE, anchor='mm')
        dr.line((tx(t), Y0 - 2, tx(t), YB - 4), fill=INK, width=3)
        if a.still is not None: im.save(f'{a.prefix}_still.png'); print('saved', f'{a.prefix}_still.png'); return
        out.stdin.write(np.asarray(im).tobytes())
    out.stdin.close(); out.wait(); print('saved', f'{a.prefix}_final.mp4', n, 'frames')


def card(a, R, cols, pl, P, names):
    """The closing card: hits and needless stops of every planner over all 200 episodes with p = .5."""
    im = Image.new('RGB', (KW, KH), WHITE); d = Draw(im); v = {k: rates(R, cols, pl, P, k) for k in names}
    ft, fs, fh, fn, fsub, fv, fk, ff = font(54, 'SemiBold'), font(28, 'Regular'), font(32, 'SemiBold'), font(40, 'SemiBold'), font(24, 'Regular'), font(36, 'SemiBold'), font(32, 'Medium'), font(22, 'Regular')
    X, C1, C2, BARW = 150, 620, 1200, 380
    d.text((X, 120), 'Over all 200 episodes with p = 0.5', font=ft, fill=INK, anchor='lm')
    d.text((X, 184), 'In 100 of them the pedestrian goes on into the car\'s path. In the other 100 the pedestrian turns back.', font=fs, fill=GREY, anchor='lm')
    for x_, h, s_ in ((C1, 'Hits the pedestrian', 'of the 100 who go on'), (C2, 'Stops needlessly', 'of the 100 who turn back')):
        d.text((x_, 290), h, font=fh, fill=INK, anchor='lm'); d.text((x_, 330), s_, font=fsub, fill=GREY, anchor='lm')
    for j, k in enumerate(names):
        cy = 430 + 112 * j; nm, sub = short(k)
        d.line((X, cy - 56, W - X, cy - 56), fill=LINE, width=2)
        d.text((X, cy - 14), nm, font=fn, fill=INK, anchor='lm'); d.text((X, cy + 26), sub, font=fsub, fill=GREY, anchor='lm')
        for x_, q, colr in ((C1, v[k][0], RED), (C2, v[k][1], ORANGE)):
            if round(q) > 0: d.rounded_rectangle((x_, cy - 22, x_ + max(BARW * q / 100, 8), cy + 22), 6, fill=colr)
            d.text((x_ + BARW * q / 100 + 16 if round(q) > 0 else x_, cy), f'{q:.0f}%', font=fv, fill=INK if round(q) > 0 else FAINT, anchor='lm')
    y_ = 430 + 112 * len(names) - 56; d.line((X, y_, W - X, y_), fill=LINE, width=2)
    stops = ', '.join(f'{v[k][1]:.0f}% for {short(k)[0]}' for k in names if k.startswith('s_'))
    d.text((X, y_ + 58), f'A car that only looks hits {v["vis"][0]:.0f}% of the pedestrians who go on. The planners that forecast never hit.', font=fk, fill=INK, anchor='lm')
    d.text((X, y_ + 106), f'They differ in needless stops: {v["mu"][1]:.0f}% for the exact forecast, {stops}.', font=fk, fill=INK, anchor='lm')
    d.text((X, 1040), 'The car brakes when a forecast puts at least 0.25 of a pedestrian in its path. Memory models: mean of three seeds (the clips show seed 0).', font=ff, fill=GREY, anchor='lm')
    assert all(v[k][0] == 0 for k in names if k != 'vis'), 'the takeaway line says that no forecasting planner hits'
    im.save(f'{a.prefix}_card.png')
    subprocess.check_call(['ffmpeg', '-y', '-loglevel', 'error', '-loop', '1', '-r', str(FPS), '-i', f'{a.prefix}_card.png', '-t', str(a.card), '-an', '-c:v', 'libx264', '-preset', 'slow',
                           '-crf', '12', '-pix_fmt', 'yuv420p', '-r', str(FPS), f'{a.prefix}_card.mp4'])
    print('saved', f'{a.prefix}_card.mp4')


def runs(m):
    """(first, last) index pairs of the True runs of a boolean array."""
    out, s = [], None
    for q, v in enumerate(list(m) + [False]):
        if v and s is None: s = q
        if not v and s is not None: out.append((s, q - 1)); s = None
    return out


if __name__ == '__main__':
    main()
