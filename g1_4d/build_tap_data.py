"""Episodes with several touches (dribbles, dribble -> kick) as one file for build_mlp_data.py --extra-npz.

The reference of every new piece starts at the real robot; heal_resets() removes those jumps. good episodes only.

    python g1_4d/build_tap_data.py --out ~/g1_diffusion/data/mlp_taps.npz
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.build_multistage_data import heal_resets  # noqa: E402
from g1_4d.se2 import stable_heading  # noqa: E402

D = os.path.expanduser("~/g1_diffusion/data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=[f"{D}/dribble_kick/dk_thr234.npz", f"{D}/dribble/dribble_v2.npz",
                                                 f"{D}/dribble/dribble_v2_fast.npz"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    X, clip, jump = [], [], []
    for p in a.src:
        d = np.load(p)
        O, L, F, good = d["observations"], d["ep_length"], d["phase"], d["ep_good"].astype(bool)
        P = d["piece"] if "piece" in d.files else np.zeros(len(O), np.int8)
        st = np.r_[0, np.cumsum(L)[:-1]]
        for i in np.flatnonzero(good):
            s = slice(st[i], st[i] + L[i])
            x = O[s].copy()
            x[:, 3:5] = stable_heading(x)
            y = heal_resets(x, F[s], P[s])
            jump.append([np.abs(np.diff(v[:, c], axis=0)).max() for v in (x, y) for c in (slice(0, 2), slice(24, 53))])
            X.append(y.astype(np.float32))
            clip.append(f"{os.path.basename(p)}:{i}")
        print(f"[taps] {p}: {good.sum()} good episodes", flush=True)
    n = np.array([len(x) for x in X], np.int64)
    k = len(n)
    o = np.concatenate(X)
    term = np.zeros(len(o), bool)
    term[np.cumsum(n) - 1] = True
    np.savez(os.path.expanduser(a.out), observations=o, terminals=term, ep_length=n, ep_source=np.array(["cfgen"] * k),
             ep_clip=np.array(clip), ep_fell=np.zeros(k, bool), ep_touched=np.ones(k, bool), control_hz=50)
    j = np.percentile(jump, 90, axis=0)
    print(f"[taps] {k} episodes, {n.sum() / 50 / 3600:.1f} h | largest change per 0.02 s (p90 over episodes): pelvis "
          f"{j[0]:.3f} -> {j[2]:.3f} m, joints {j[1]:.2f} -> {j[3]:.2f} rad -> {a.out}")


if __name__ == "__main__":
    main()
