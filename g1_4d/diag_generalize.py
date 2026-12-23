"""Start jump of the still planned ball (raw samples, no pin) on seen / slightly shifted / unseen conditions.

    python g1_4d/diag_generalize.py RUN_NAME EPOCH
  train     training episodes, own end          shift15  same, ball + end state moved together by 15 cm
  tmplend   training starts + template end;  tmpl_h / _xy / _v: only the end heading / positions / ball velocity
  heldout   HF test-split episodes, own end     test     the fixed test problems + terminal template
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
rng = np.random.default_rng(0)


def ends(name, with_goal=False):
    K = np.load(os.path.expanduser(f"~/g1_diffusion/data/{name}.npz"), allow_pickle=True)
    o, L = K["observations"], K["ep_length"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    S, E = o[st], o[st + L - 1]
    i = np.flatnonzero((np.linalg.norm(S[:, 14:16], axis=1) < 0.2) & (L < 640))
    i = rng.choice(i, min(64, len(i)), replace=False)
    return (S[i].copy(), E[i].copy()) + ((K["ep_goal"][i].astype(np.float32),) if with_goal else ())


S, E, G = ends("g1soccer_kicks_right", True)
a = rng.uniform(-np.pi, np.pi, len(S))
d = 0.15 * np.c_[np.cos(a), np.sin(a)]
S2, E2 = S.copy(), E.copy()
S2[:, 11:13] += d
for c in ((0, 2), (11, 13)):
    E2[:, c[0]:c[1]] += d
T = P["start"][::2]
sets = dict(train=(S, E), shift15=(S2, E2), heldout=ends("g1soccer_kick_big_heldout"),
            test=(T, np.stack([pl.template.end_state(s, g) for s, g in zip(T, P["goal"][::2])])))
# training starts (and their true kick direction) with the planner's template end state instead of their own end
Et = np.stack([pl.template.end_state(x, g) for x, g in zip(S, G)])
sets["tmplend"] = (S, Et)
for nm_, cc in (("tmpl_h", [3, 4]), ("tmpl_xy", [0, 1, 11, 12]), ("tmpl_v", [14, 15])):   # only these from the template
    e_ = E.copy()
    e_[:, cc] = Et[:, cc]
    sets[nm_] = (S, e_)
only = sys.argv[3].split(",") if len(sys.argv) > 3 else list(sets)
for n, (s, e) in [(k, v) for k, v in sets.items() if k in only]:
    torch.manual_seed(0)
    j, best = [], []
    for x, y in zip(s, e):
        c = pl.policy.gen_cond_stgl(dict(st_gl=np.stack([x[pl.plan_cols], y[pl.plan_cols]])[:, None, :]), b_s=8)
        v = np.linalg.norm(np.asarray(c.trajs_list_topn_bl, float)[:, 1:11, 2:4].mean(1) - x[11:13], axis=1)
        j += list(v)
        best.append(v.min())
    print(f"[gen] {run:18s} {n:8s} n={len(s)} jump p50 {np.median(j):.2f} p90 {np.percentile(j, 90):.2f} "
          f">0.15m {np.mean(np.array(j) > .15):.0%} | problems with no sample under 0.15 m: "
          f"{np.mean(np.array(best) > .15):.0%}", flush=True)
