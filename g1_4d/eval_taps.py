"""Offline check of an MLP on plans with several touches: the recorded 4D path of held-out dribble episodes is expanded
to 53D; does a foot reach the ball at every touch, and how far are the joints from the recording?

    python g1_4d/eval_taps.py runs/mlp_taps_aug8/mlp.npz runs/mlp_kmt_aug8/mlp.npz
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.build_mlp_data import clip_group, split_of  # noqa: E402
from g1_4d.expander import Expander  # noqa: E402
from g1_4d.features import touch_steps  # noqa: E402


def reach(x, m):
    w = slice(max(0, m - 3), m + 2)
    b = x[max(0, m - 1), 11:14]
    return min(np.linalg.norm(x[w, 5:8] - b, axis=1).min(), np.linalg.norm(x[w, 8:11] - b, axis=1).min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mlp", nargs="+")
    ap.add_argument("--data", default=os.path.expanduser("~/g1_diffusion/data/mlp_taps.npz"))
    ap.add_argument("--n", type=int, default=80)
    a = ap.parse_args()
    d = np.load(a.data)
    O, L = d["observations"], d["ep_length"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    val = [i for i in range(len(L)) if split_of("cfgen", "-", clip_group("cfgen", "", i), 0.1) == "val"]
    val = np.random.default_rng(0).permutation(val)[:a.n]
    S = [O[st[i]:st[i] + L[i]:5] for i in val]
    T = [touch_steps(x[:, 11:13], x[:, :2]) for x in S]

    def row(name, Y):
        R = [[reach(y, m) for m in t] for y, t in zip(Y, T)]
        first, rest = np.array([r[0] for r in R if r]), np.concatenate([r[1:] for r in R if len(r) > 1])
        err = [np.degrees(np.sqrt(((y[:, 24:53] - x[:, 24:53]) ** 2).mean())) for x, y in zip(S, Y)]
        print(f"{name:28s} foot to ball at the touch, m: first p50/90 {np.percentile(first, 50):.2f}/{np.percentile(first, 90):.2f}, "
              f"later p50/90 {np.percentile(rest, 50):.2f}/{np.percentile(rest, 90):.2f} | within 0.22 m: first "
              f"{np.mean(first < .22):.0%}, later {np.mean(rest < .22):.0%} | joint error p50 {np.median(err):.1f} deg", flush=True)

    print(f"{len(S)} held-out episodes, touches per episode p50 {np.median([len(t) for t in T]):.0f}")
    row("recorded", S)
    for p in a.mlp:
        E = Expander(p, contact_mode="plan")
        row(p.split("/")[-2], [E.expand(x[:, list(E.cfg_plan_cols)], x[0]) for x in S])


if __name__ == "__main__":
    main()
