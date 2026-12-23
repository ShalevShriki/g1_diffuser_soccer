"""Why does the last kick often only touch the ball? (28% of all episodes of the 14-dim models, more than half of the failures)
All kick stages of runs/ms_eval/<test>.npz.parts of the 14-dim models on the new layouts (seeds 78, 79): what the diffusion
planned, where the robot really stood, and how fast the ball left.

    python g1_4d/weak_kicks.py            -> runs/overfit/weak_kicks.json
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g1_4d.features import touch_steps  # noqa: E402
from g1_4d.state4d import BALL_POS, BALL_VEL, yaw_of  # noqa: E402

MODELS = dict(base="h14v4", A="h14v4aug", B="h14v4reg", C="h14v5", D="h14v5aug")


def ang(a):
    return np.degrees(np.abs((a + np.pi) % (2 * np.pi) - np.pi))


def kick_row(r):
    """Numbers of the kick stage, or None when the episode never got there."""
    if "error" in r or not np.isfinite(r["switch_dist"]) or r["outcome"] == "none":
        return None
    x, A = r["_arrays"]["plan10"][-1].astype(float), r["_arrays"]
    S, t0 = A["states"].astype(float), r["plans"][-1]["tick"]
    p, b, g = x[:, :2], x[:, 2:4], x[0, 4:6]
    ts = touch_steps(x[:, 2:4], x[:, :2])
    if not ts:
        return None
    t = ts[0]
    u = (g - b[0]) / max(np.linalg.norm(g - b[0]), 1e-6)
    n = np.array([-u[1], u[0]])
    rel = p[t] - b[0]
    v = np.linalg.norm(S[t0:, BALL_VEL][:, :2], axis=1)
    k = t0 + int(np.argmax(v > 0.3)) if (v > 0.3).any() else None           # the ball really starts to move
    o = dict(speed=float(v.max()), kick=r["outcome"] == "kick", plan_power=float((b[min(len(b) - 1, t + 5)] - b[max(0, t - 1)]) @ u),
             plan_speed=float(np.linalg.norm(np.diff(b, axis=0), axis=1)[:-1].max() * 10), plan_behind=float(-rel @ u), plan_side=float(rel @ n),
             plan_run=float(np.linalg.norm(p[t] - p[max(0, t - 5)]) * 2), start_dist=float(np.linalg.norm(p[0] - b[0])), plan_time=t / 10.0,
             after_tap=len(r["taps"]) > 0, dist=float(r["switch_dist"]), thr=r["thr"], votes=r["plans"][-1]["votes"])
    if k is not None and k < len(S):
        rr = S[k, :2] - S[k, BALL_POS][:2]
        o.update(real_behind=float(-rr @ u), real_side=float(rr @ n), real_run=float(np.linalg.norm(S[k, :2] - S[max(t0, k - 25), :2]) * 2),
                 real_turn=float(ang(yaw_of(S[k]) - np.arctan2(u[1], u[0]))), late=float((k - t0) / 50 - t / 10),
                 off=float(np.linalg.norm(S[k, :2] - (S[k, BALL_POS][:2] + rel))))
    return o


def main():
    R = []
    for m, f in MODELS.items():
        for s in (80, 200):
            for q in sorted(glob.glob(f"{ROOT}/runs/ms_eval/{f}_{s}k_s7[89].npz.parts/*.pkl")):
                with open(q, "rb") as fh:
                    o = kick_row(pickle.load(fh))
                if o:
                    R.append(dict(model=m, steps=s, **o))
    y, v = np.array([r["kick"] for r in R], float), np.array([r["speed"] for r in R])
    print(f"{len(R)} kick stages, strict kicks {y.mean():.0%}; ball speed p10..p90", np.percentile(v, [10, 25, 50, 75, 90]).round(2))
    print("ball speed of the failed ones: " + ", ".join(f"{lo}-{hi} m/s {np.mean((v[y == 0] >= lo) & (v[y == 0] < hi)):.0%}" for lo, hi in ((0, .5), (.5, 1), (1, 1.3), (1.3, 1.5), (1.5, 9))))
    out = dict(n=len(R), strict=float(y.mean()), features={})
    for k in [k for k in R[0] if k not in ("model", "steps", "kick", "speed")]:
        w = np.array([float(r.get(k, np.nan)) for r in R])
        ok = np.isfinite(w)
        e = np.unique(np.quantile(w[ok], np.linspace(0, 1, 6)))
        b = np.clip(np.searchsorted(e, w, side="right") - 1, 0, len(e) - 2)
        rank = lambda a: np.argsort(np.argsort(a))  # noqa: E731
        c = float(np.corrcoef(rank(w[ok]), rank(v[ok]))[0, 1])
        g = [float(y[ok & (b == i)].mean()) for i in range(len(e) - 1) if (ok & (b == i)).any()]
        out["features"][k] = dict(edges=e.tolist(), strict=g, rank_corr_with_ball_speed=c)
        print(f"{k:12s} rank corr with ball speed {c:+.2f} | strict kicks by fifth: " + " ".join(f"{100 * q:.0f}%" for q in g) + " | edges " + " ".join(f"{q:.2f}" for q in e))
    json.dump(out, open(f"{ROOT}/runs/overfit/weak_kicks.json", "w"), indent=1)


if __name__ == "__main__":
    main()
