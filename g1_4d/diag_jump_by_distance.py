"""Start jump of the planned still ball (see diag_start_jump.py) against the robot-ball distance.

    python g1_4d/diag_jump_by_distance.py RUN_NAME EPOCH

Uses the 128 test problems with ONLY the ball distance changed (same ball direction, same kick vector), raw samples.
"""
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g1_4d.planner4d_server import CD, Planner4D  # noqa: E402

run, ep = sys.argv[1], sys.argv[2]
os.chdir(CD)
rd = glob.glob(f"{ROOT}/runs/{run}/g1soccer-kick-v0/diffusion/*/")[0].rstrip("/")
mlp = f"{ROOT}/runs/{'mlp_kmt_aug8' if '_o4d_' in rd else 'mlp6d_kmt_aug8'}/mlp.npz"
P = np.load(f"{ROOT}/runs/full_eval/problems.npz")
pl = Planner4D(rd, mlp, epoch=ep, weights="ema", contact_mode="plan", pin_ball=False)
pl.policy.n_comp = 1
for dist in (0.4, 0.7, 1.0, 1.5, 2.0, 2.4):
    torch.manual_seed(0)
    j = []
    for s, g in zip(P["start"][::2], P["goal"][::2]):
        s = s.copy()
        b = s[11:13].copy()
        s[11:13] = b / np.linalg.norm(b) * dist
        e = pl.template.end_state(s, g[:2] - b + s[11:13])
        c = pl.policy.gen_cond_stgl(dict(st_gl=np.stack([s[pl.plan_cols], e[pl.plan_cols]])[:, None, :]), b_s=8)
        j += list(np.linalg.norm(np.asarray(c.trajs_list_topn_bl, float)[:, 1:11, 2:4].mean(1) - s[11:13], axis=1))
    print(f"[dist] {run:18s} ball {dist:.1f} m  jump p50 {np.median(j):.2f}  p90 {np.percentile(j, 90):.2f}  "
          f">0.15m {np.mean(np.array(j) > .15):.0%}", flush=True)
