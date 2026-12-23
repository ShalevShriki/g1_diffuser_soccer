"""The diffusion's kick plans stop ~0.16 m behind the ball, wait and jump 0.3 m at the touch (recorded kicks run through the ball at
0.7 m/s). through_ball() replaces the pelvis path around the touch by a smooth curve with the same ends. As a script: arms for
kick_test.py sim, made from saved kick_test.py plans.

    python g1_4d/kick_smooth.py --plans runs/tap_test/kick_plans.npz --out runs/tap_test/kick_smooth.npz          (compdfu env)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.features import touch_steps  # noqa: E402


def through_ball(p, t, before=7, after=4):
    """Pelvis path p (H, 2) at 10 Hz, touch at step t: a cubic curve from step t - before to t + after that keeps both end
    points and the speed (mean of 3 steps) at both ends."""
    p = np.array(p, np.float64)
    a, b = max(0, t - before), min(len(p) - 1, t + after)
    n = b - a
    if n < 3:
        return p
    va = (p[a] - p[max(0, a - 3)]) / max(1, a - max(0, a - 3))
    vb = (p[min(len(p) - 1, b + 3)] - p[b]) / max(1, min(len(p) - 1, b + 3) - b)
    s = np.linspace(0, 1, n + 1)[:, None]
    p[a:b + 1] = ((2 * s ** 3 - 3 * s ** 2 + 1) * p[a] + (s ** 3 - 2 * s ** 2 + s) * n * va
                  + (-2 * s ** 3 + 3 * s ** 2) * p[b] + (s ** 3 - s ** 2) * n * vb)
    return p


def tidy_ball(x, ball):
    """A plan (H, 4+) made without holding the ball (pin_ball = False): the planned ball rests a few cm away from the real one and
    wanders a little. Until its first touch the ball is set to its real place `ball`; its path afterwards, and the robot (fading in until
    0.5 s before the touch), are moved by the same offset, so robot and ball stay as far apart as the model planned."""
    x = np.array(x, np.float64)
    v = np.linalg.norm(np.diff(x[:, 2:4], axis=0), axis=1)
    near = np.linalg.norm(x[:-1, :2] - x[:-1, 2:4], axis=1) < 0.6
    m = np.flatnonzero((v > 0.05) & near & (np.arange(len(v)) > 2))
    if not len(m):
        return x
    t = int(m[0])                                                           # last step with the ball at rest
    off = np.asarray(ball, np.float64)[:2] - np.median(x[1:t + 1, 2:4], axis=0)
    w = np.clip(np.arange(len(x)) / max(1.0, t - 5.0), 0.0, 1.0)
    x[:, :2] += (w * w * (3 - 2 * w))[:, None] * off
    x[:, 2:4] += off
    x[:t + 1, 2:4] = np.asarray(ball, np.float64)[:2]
    return x


def faster_swing(plan, t, speed, before=6, after=3):
    """53D plan (H, 53) at 10 Hz with the touch at step t: the part from `before` steps before to `after` steps after the touch is played
    `speed` times as fast (joints, body and ball together), the rest unchanged; contacts are taken from the nearest step."""
    plan = np.asarray(plan, np.float32)
    a, b = max(0, t - before), min(len(plan) - 1, t + after)
    if b - a < 3 or speed == 1:
        return plan
    src = np.r_[np.arange(a), np.arange(a, b, speed), np.arange(b, len(plan))]                 # source time of every new step
    i = np.minimum(np.floor(src).astype(int), len(plan) - 2)
    w = (src - i)[:, None]
    q = (1 - w) * plan[i] + w * plan[i + 1]
    q[:, 3:5] /= np.maximum(np.linalg.norm(q[:, 3:5], axis=1, keepdims=True), 1e-6)
    q[:, 16:18] = plan[np.minimum(np.round(src).astype(int), len(plan) - 1), 16:18]
    return q.astype(np.float32)


def main():
    from g1_4d.expander import Expander
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True)
    ap.add_argument("--mlp", default="runs/mlp6d_taps_aug8/mlp.npz")
    ap.add_argument("--dfu", nargs="+", default=["old80", "C200"])
    ap.add_argument("--windows", nargs="+", default=["7:4", "10:4"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.plans, allow_pickle=True)
    E = Expander(a.mlp, contact_mode="plan")
    cols = list(E.cfg_plan_cols)
    arms, jump = {}, {}
    for n in a.dfu:
        for w in a.windows:
            before, after = map(int, w.split(":"))
            arms[f"{n}_{before}_{after}"] = q = []
            for d, s in zip(z[f"plan_{n}"], z["plan_rec53"]):
                d = np.asarray(d)
                t = touch_steps(d[:, 11:13], d[:, :2]) if len(d) else []
                if not t:
                    q.append(d)
                    continue
                x = d[:, cols].astype(np.float32)
                jump.setdefault(n, []).append(np.linalg.norm(np.diff(x[max(0, t[0] - 3):t[0] + 5, :2], axis=0), axis=1).max())
                x[:, :2] = through_ball(x[:, :2], t[0], before, after)
                jump.setdefault(f"{n}_{before}_{after}", []).append(np.linalg.norm(np.diff(x[max(0, t[0] - 3):t[0] + 5, :2], axis=0), axis=1).max())
                q.append(E.expand(x, s[0]))
    print("[kick_smooth] largest body step (m per 0.1 s) around the touch, median: " + ", ".join(f"{k} {np.median(v):.2f}" for k, v in jump.items()))
    np.savez(a.out, seed=z["seed"], goal=z["goal"], ball=z["ball"], arms=list(arms),
             **{f"plan_{k}": np.array(list(v) + [None], dtype=object)[:-1] for k, v in arms.items()})


if __name__ == "__main__":
    main()
