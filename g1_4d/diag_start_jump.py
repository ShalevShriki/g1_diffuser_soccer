"""Does the diffusion respect the start position of the still ball? Raw samples (no ball pin).

    python g1_4d/diag_start_jump.py RUN_NAME EPOCH[,EPOCH..]      (RUN_NAME = folder in runs/)

Two sets of (start, end) conditions:
  test   the 64 first fixed problems + terminal template (what full_eval uses)
  train  64 still-ball training episodes with their own last state as the end
Per set: jump  = |mean planned ball in steps 1..10 - conditioned start ball| (m), median / p90 / share > 0.15 m
         snap  = distance from that planned ball to the nearest training start ball, vs the same for the true start
"""
import glob
import os
import pickle
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g1_4d.planner4d_server import CD, Planner4D  # noqa: E402

run, epochs = sys.argv[1], sys.argv[2].split(",")
os.chdir(CD)
rd = glob.glob(f"{ROOT}/runs/{run}/g1soccer-kick-v0/diffusion/*/")[0].rstrip("/")
six = "_o4d_" not in rd
mlp = f"{ROOT}/runs/{'mlp6d_kmt_aug8' if six else 'mlp_kmt_aug8'}/mlp.npz"
P = np.load(f"{ROOT}/runs/full_eval/problems.npz")
K = np.load(os.path.expanduser("~/g1_diffusion/data/g1soccer_kicks_right.npz"), allow_pickle=True)
o, L = K["observations"], K["ep_length"]
st = np.r_[0, np.cumsum(L)[:-1]]
S, E = o[st], o[st + L - 1]
still = np.linalg.norm(S[:, 14:16], axis=1) < 0.2
pick = np.random.default_rng(0).choice(np.flatnonzero(still & (L < 640)), 64, replace=False)
tb = S[still][:, 11:13]
for ep in epochs:
    pl = Planner4D(rd, mlp, epoch=ep, weights="ema", contact_mode="plan", pin_ball=False)
    cols, nm = pl.plan_cols, pl.normalizer.normalizers["observations"]
    pl.policy.n_comp = 1
    for name, s, e in (("test", P["start"][:64], np.stack([pl.template.end_state(a, g) for a, g in
                                                           zip(P["start"][:64], P["goal"][:64])])),
                       ("train", S[pick], E[pick])):
        torch.manual_seed(0)
        jump, snap, true = [], [], []
        for a, b in zip(s, e):
            c = pl.policy.gen_cond_stgl(dict(st_gl=np.stack([a[cols], b[cols]])[:, None, :]), b_s=8).trajs_list_topn_bl
            q = np.asarray(c, float)[:, 1:11, 2:4].mean(1)
            jump += list(np.linalg.norm(q - a[11:13], axis=1))
            snap += [np.linalg.norm(tb - x, axis=1).min() for x in q]
            true.append(np.linalg.norm(tb - a[11:13], axis=1).min())
        j = np.array(jump)
        print(f"[jump] {run:18s} ep {ep:>6s} {name:5s} jump p50 {np.median(j):.2f} p90 {np.percentile(j, 90):.2f} "
              f">0.15m {np.mean(j > .15):.0%} | nearest training ball: plan {np.median(snap):.2f} true start {np.median(true):.2f}",
              flush=True)
