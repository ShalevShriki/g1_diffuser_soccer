"""Do taps fail because the diffusion plans them too weak? Reads the plans and what the ball really did from
runs/ms_eval/*.npz.parts: planned ball movement toward the goal in the first 0.5 s of the next touch, against the real
movement of the ball after it (toward the goal, until it lies still). good tap = more than 0.2 m toward the goal.
For the kick: planned ball speed over the first 0.5 s against a strict kick.

    python g1_4d/weak_taps.py            -> runs/overfit/weak_taps.json
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g1_4d.ckpt_table import TESTS  # noqa: E402
from g1_4d.features import touch_steps  # noqa: E402

EDGE = (-9, 0.3, 0.45, 0.6, 0.75, 9)


def power(x):
    """Planned ball movement toward the goal from just before the first touch to 0.5 s after it."""
    p, b, g = x[:, :2].astype(float), x[:, 2:4].astype(float), x[0, 4:6].astype(float)
    ts = touch_steps(b, p)
    if not ts:
        return None
    t, u = ts[0], (g - b[0]) / max(np.linalg.norm(g - b[0]), 1e-6)
    return float((b[min(len(x) - 1, t + 5)] - b[max(0, t - 1)]) @ u)


def main():
    tap, kick = [], []                                                      # (model, steps, first plan?, power, good)
    for (m, s), fs in TESTS.items():
        for f in fs:
            for q in glob.glob(f"{ROOT}/runs/ms_eval/{f}.npz.parts/*.pkl"):
                with open(q, "rb") as fh:
                    r = pickle.load(fh)
                if "error" in r or "_arrays" not in r:
                    continue
                for i, (p, x) in enumerate(zip(r["plans"], r["_arrays"]["plan10"])):
                    w = power(x)
                    if w is None:
                        continue
                    if p["act"] == 2:
                        kick.append((m, s, i == 0, w, r["outcome"] == "kick"))
                    elif i < len(r["taps"]):
                        tap.append((m, s, i == 0, w, r["taps"][i]["along"] > 0.2, r["taps"][i]["along"]))
    out = {}
    for name, T in (("tap", tap), ("kick", kick)):
        w, g = np.array([t[3] for t in T]), np.array([t[4] for t in T])
        E = EDGE if name == "tap" else (-9, 0.6, 0.8, 1.0, 1.2, 9)
        b = [(w >= lo) & (w < hi) for lo, hi in zip(E[:-1], E[1:])]
        out[name] = dict(edges=E, n=[int(k.sum()) for k in b], good=[float(g[k].mean()) if k.any() else None for k in b], rows=[])
        print(f"{name}: all models, {len(w)} plans | by planned ball movement in 0.5 s (m):",
              " ".join(f"{lo if lo > -9 else 0}..{hi if hi < 9 else ''} {g[k].mean():.0%} of {k.sum()}" for lo, hi, k in zip(E[:-1], E[1:], b) if k.any()))
        if name == "tap":
            print("   correlation planned / real ball movement", np.corrcoef(w, [t[5] for t in T])[0, 1].round(2))
        weak = 0.45 if name == "tap" else 0.8
        for m, s in TESTS:
            k = np.array([t[0] == m and t[1] == s for t in T])
            if k.any():
                f = k & np.array([t[2] for t in T])
                r = dict(model=m, steps=s, n=int(k.sum()), weak=float((w[k] < weak).mean()), weak_first=float((w[f] < weak).mean()) if f.any() else None,
                         median=float(np.median(w[k])), good=float(g[k].mean()), good_if_strong=float(g[k & (w >= weak)].mean()),
                         good_if_weak=float(g[k & (w < weak)].mean()) if (k & (w < weak)).any() else None)
                out[name]["rows"].append(r)
                print(f"   {m} {s:3d}k: planned weak (< {weak}) {r['weak']:.0%}" + (f" (first plans {r['weak_first']:.0%})" if f.any() else "")
                      + f", median {r['median']:.2f} | good {r['good']:.0%}, if strong {r['good_if_strong']:.0%}, if weak {r['good_if_weak'] if r['good_if_weak'] is None else round(r['good_if_weak'], 2)}")
    json.dump(out, open(f"{ROOT}/runs/overfit/weak_taps.json", "w"), indent=1)


if __name__ == "__main__":
    main()
