"""Training loss over the steps from the slurm logs (one value per 100 steps = one batch of 128), averaged per 10k steps.

    python g1_4d/train_curve.py v3=208237 v4=209114 14d=209115 --out runs/overfit/train_curves.json
"""
import argparse
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("jobs", nargs="+")
ap.add_argument("--out", default="")
a = ap.parse_args()
res = {}
for s in a.jobs:
    name, j = s.split("=")
    t = open(glob.glob(f"{ROOT}/slurm/logs/*_{j}.out")[0], errors="ignore").read()
    r = np.array([(int(m[1]), float(m[2])) for m in re.finditer(r"(?:^|[\r\n])(\d+):\s+([0-9.]+) \|", t)])
    b = (r[:, 0] // 10000).astype(int)
    res[name] = [dict(ksteps=int(k + 1) * 10, loss=float(r[b == k, 1].mean()), sem=float(r[b == k, 1].std() / np.sqrt((b == k).sum())),
                      sd=float(r[b == k, 1].std())) for k in range(b.max() + 1) if (b == k).sum() > 20]
    print(name, "steps", int(r[-1, 0]), "| mean loss per 10k steps:", " ".join(f"{x['ksteps']}k {x['loss']:.5f}" for x in res[name]))
    print("   noise of one batch (sd / mean):", " ".join(f"{x['sd'] / x['loss']:.2f}" for x in res[name][::4]))
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
