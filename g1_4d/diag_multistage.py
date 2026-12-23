"""Does the multi-stage diffusion switch from dribble to kick at the distance it was told? Offline, no simulator.

Same random layouts for every switching distance; the training data gives the reference row ("data").

    python g1_4d/diag_multistage.py --data                                      # reference only, no GPU
    python g1_4d/diag_multistage.py runs/diffusion10d_ms/.../<config>_T512 --epoch 0 --n 24
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def table(name, R):
    f = lambda k: np.array([r[k] for r in R], float)  # noqa: E731
    med = lambda k: np.nanmedian(f(k))  # noqa: E731
    has = f("switch") >= 0
    right = np.mean([r["order"] in ("wdk", "dk", "wdkw", "dkw") for r in R])     # a stand may follow the kick
    early = np.mean(f("switch_dist")[has] > f("thr")[has] + 0.3) if has.any() else np.nan
    print(f"{name:16s} n {len(R):4d} | order walk-dribble-kick {right:4.0%} | no kick {1 - has.mean():4.0%} | ball to goal at "
          f"the switch p10/50/90 {np.round(np.nanpercentile(f('switch_dist'), [10, 50, 90]), 2) if has.any() else '-'} "
          f"(> thr + 0.3: {early:4.0%}) | ball speed dribble {med('dribble_speed'):.2f} kick {med('kick_speed'):.2f} m/s | "
          f"closest to goal {med('min_dist'):.2f} | robot-ball when it first moves {med('robot_to_ball'):.2f} | "
          f"jump per 0.1 s p50/90: ball {np.percentile(f('jump_ball'), 50):.2f}/{np.percentile(f('jump_ball'), 90):.2f} "
          f"pelvis {np.percentile(f('jump_pelvis'), 50):.2f}/{np.percentile(f('jump_pelvis'), 90):.2f}", flush=True)


def data_rows(path, thr):
    from g1_4d.planner_ms_desc import COLS, describe
    with np.load(os.path.expanduser(path)) as d:
        O, L, src, t = d["observations"], d["ep_length"], d["ep_source"], d["ep_switch_thr"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    return [describe(O[st[i]:st[i] + L[i]:5][:, list(COLS)]) for i in np.flatnonzero((src != "kick") & (t == thr))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--data", nargs="?", const="~/g1_diffusion/data/multistage_thr234_first.npz", default=None)
    ap.add_argument("--epoch", default="latest")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    if a.data:
        for thr in (2.0, 3.0, 4.0):
            table(f"data thr {thr:.0f}", data_rows(a.data, thr))
    if not a.run:
        return
    from g1_4d.planner_ms import MultiStagePlanner, describe
    pl = MultiStagePlanner(os.path.abspath(a.run), a.epoch, n_samples=a.samples)
    keep = {}
    for thr in (2.0, 3.0, 4.0):
        rng = np.random.default_rng(a.seed)
        torch_seed = __import__("torch").manual_seed
        R, ks = [], []
        for i in range(a.n):
            r0, th, phi, extra = rng.uniform(0.8, 1.5), rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi), rng.uniform(0.3, 2)
            ball = r0 * np.array([np.cos(th), np.sin(th)])
            goal = ball + (thr + extra) * np.array([np.cos(phi), np.sin(phi)])
            torch_seed(a.seed * 1000 + i)
            c, info = pl.plan10((0, 0), 0.0, ball, goal, thr)
            ks.append(info["n_comp"])
            R += [describe(x) for x in c]                            # every candidate: what the model does on average
            keep[f"thr{thr:.0f}_{i}"] = c
        table(f"model thr {thr:.0f}", R)
        print(f"{'':16s} plan parts used: {np.bincount(ks)[1:].tolist()} (1, 2, ... parts)")
    if a.save:
        np.savez_compressed(a.save, **keep)


if __name__ == "__main__":
    main()
