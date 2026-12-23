"""What in the diffusion's kick path is worse than in a recorded one? Parts of the recorded path (R) and of the diffusion's path (D)
from kick_test.py are exchanged, lined up at the touch, expanded by the MLP and simulated with kick_test.py sim.

    python g1_4d/kick_swap.py --plans runs/tap_test/kick_plans.npz --dfu old80 --out runs/tap_test/kick_swap.npz      (compdfu env)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.expander import Expander  # noqa: E402
from g1_4d.features import touch_steps  # noqa: E402

PART = dict(body=[0, 1], ball=[2, 3], head=[4, 5])


def swap(a, b, ta, tb, part):
    """Path a with `part` taken from b, the touch steps ta and tb on top of each other (edges repeat their last value)."""
    k = np.clip(np.arange(len(a)) - ta + tb, 0, len(b) - 1)
    z = a.copy()
    for p in part:
        z[:, PART[p]] = b[k][:, PART[p]]
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True)
    ap.add_argument("--dfu", default="old80")
    ap.add_argument("--mlp", default="runs/mlp6d_taps_aug8/mlp.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.plans, allow_pickle=True)
    E = Expander(a.mlp, contact_mode="plan")
    cols = list(E.cfg_plan_cols)
    assert cols == [0, 1, 11, 12, 3, 4], cols
    arms = {k: [] for k in ("D_again", "D_ballR", "D_headR", "D_bodyR", "R_ballD", "R_headD", "R_bodyD")}
    f = dict(R=[], D=[])
    for r53, d53 in zip(z["plan_rec53"], z[f"plan_{a.dfu}"]):
        R, D, s = r53[:, cols].astype(np.float32), np.asarray(d53)[:, cols].astype(np.float32) if len(d53) else None, r53[0]
        t = [(touch_steps(q[:, 2:4], q[:, :2]) or [-1])[0] if q is not None else -1 for q in (R, D)]
        if min(t) < 0:
            for k in arms:
                arms[k].append(np.zeros((0, 53)))
            continue
        for n, x, i in (("R", R, t[0]), ("D", D, t[1])):
            sp = np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1) * 10
            hd = np.unwrap(np.arctan2(x[:, 5], x[:, 4]))
            f[n].append([i / 10, np.linalg.norm(x[i, :2] - x[0, 2:4]), sp[max(0, i - 5):i].mean(), sp[i:i + 5].mean(), np.linalg.norm(x[min(len(x) - 1, i + 5), 2:4] - x[max(0, i - 1), 2:4]),
                         np.degrees(abs(hd[min(len(x) - 1, i + 5)] - hd[max(0, i - 5)])), np.linalg.norm(x[min(len(x) - 1, i + 1), 2:4] - x[i, 2:4]) * 10])
        for k in arms:
            base, part = k.split("_")
            p = R if base == "R" else D
            if part != "again":
                q, tp, tq = (D, t[0], t[1]) if base == "R" else (R, t[1], t[0])
                p = swap(p, q, tp, tq, [part[:-1]])
            p = p.copy()
            p[0] = s[cols]
            arms[k].append(E.expand(p, s))
    for i, n in enumerate(("touch after (s)", "robot - ball at touch (m)", "robot speed before touch (m/s)", "robot speed after touch (m/s)", "ball moves in 0.5 s (m)",
                           "robot turns around touch (deg)", "ball first step (m/s)")):
        R, D = (np.percentile(np.array(f[k])[:, i], [25, 50, 75]).round(2) for k in "RD")
        print(f"[kick_swap] {n:32s} recorded {R}  diffusion {D}")
    np.savez(a.out, seed=z["seed"], goal=z["goal"], ball=z["ball"], arms=list(arms),
             **{f"plan_{k}": np.array(list(v) + [None], dtype=object)[:-1] for k, v in arms.items()})


if __name__ == "__main__":
    main()
