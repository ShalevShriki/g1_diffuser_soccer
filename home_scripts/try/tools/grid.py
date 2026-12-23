"""Grid video: one row per model, one column per start position.  python grid.py OUT.mp4 "label=folder" ... [--eps 1 2 3 4]"""
import glob, sys
import imageio.v2 as iio, numpy as np
from PIL import Image, ImageDraw, ImageFont
a = sys.argv[1:]; MAX = 75 * 25; eps = [1, 2, 3, 4]
if "--eps" in a: k = a.index("--eps"); eps = [int(v) for v in a[k + 1:]]; a = a[:k]
out, rows = a[0], [v.split("=", 1) for v in a[1:]]; W, H = 480, 270; f = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
tiles = []
for lab, d in rows:
    for e in eps:
        p = glob.glob(f"{d}/episode_{e}_*.mp4")[0]; fr = [np.asarray(Image.fromarray(x).resize((W, H), Image.BILINEAR)) for _, x in zip(range(MAX), iio.get_reader(p))]; cut = len(fr) == MAX
        won = "NO_GOAL" not in p; res = []
        for i, x in enumerate(fr):
            im = Image.fromarray(x); dr = ImageDraw.Draw(im); done = i > len(fr) - 40
            dr.rectangle([0, H - 22, W, H], fill=(120, 90, 0) if cut and done else ((20, 110, 50) if won else (150, 30, 30)) if done else (0, 0, 0))
            dr.text((6, H - 20), f"{lab} | start {e}" + (" | still trying after 75 s" if cut else " | BALL AT THE GOAL" if won else " | no goal") * done, fill=(255, 255, 255), font=f); res.append(np.asarray(im))
        tiles.append(res)
n = max(map(len, tiles)); w = iio.get_writer(out, fps=25, macro_block_size=1, quality=6)
for i in range(n + 25):
    t = [v[min(i, len(v) - 1)] for v in tiles]; w.append_data(np.vstack([np.hstack(t[r * len(eps):(r + 1) * len(eps)]) for r in range(len(rows))]))
w.close(); print(out, n / 25, "s")
