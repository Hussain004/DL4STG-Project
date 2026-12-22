"""python3 scripts/carla/fig_carla.py PREFIX OUT.jpg [T1 T2]      (local; ffmpeg + Pillow)
2 x 2 still figure for the report from the two camera videos PREFIX_driver.mp4 and PREFIX_top.mp4 that make_video.py wrote: driver's view and top view at T1 (pedestrian hidden, default 3.0 s) and T2 (pedestrian steps out, 3.6 s)."""
import os, sys, subprocess, tempfile
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); FONTS = os.path.abspath(os.path.join(HERE, '..', '..', 'presentation', 'final', 'fonts'))
prefix, out = sys.argv[1], sys.argv[2]; T = [float(t) for t in sys.argv[3:5]] if len(sys.argv) > 4 else [3.0, 3.6]
K = 1.5                                                     # 1.5x the first version (640 x 360 panels), same layout and aspect ratio
w, h, pad, top = round(640 * K), round(360 * K), round(8 * K), round(34 * K)
f = ImageFont.truetype(os.path.join(FONTS, 'GoogleSans-Medium.ttf'), round(22 * K)); tmp = tempfile.mkdtemp()
def grab(cam, t):
    p = os.path.join(tmp, f'{cam}_{t}.png'); subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', str(t), '-i', f'{prefix}_{cam}.mp4', '-frames:v', '1', p], check=True); return Image.open(p).convert('RGB').resize((w, h), Image.LANCZOS)
im = Image.new('RGB', (2 * w + pad, top + 2 * h + pad), 'white'); d = ImageDraw.Draw(im)
for c, name in enumerate(("driver's view", 'top view')): d.text((c * (w + pad) + 4 * K, 5 * K), name, font=f, fill=(22, 26, 34))
for r, t in enumerate(T):
    for c, cam in enumerate(('driver', 'top')): im.paste(grab(cam, t), (c * (w + pad), top + r * (h + pad)))
    d.rectangle((6 * K, top + r * (h + pad) + h - 38 * K, 156 * K, top + r * (h + pad) + h - 8 * K), fill=(22, 26, 34)); d.text((14 * K, top + r * (h + pad) + h - 36 * K), f't = {t:.1f} s', font=f, fill=(246, 247, 249))
im.save(out, quality=95); print('saved', out, im.size)
