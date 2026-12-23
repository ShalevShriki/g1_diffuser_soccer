"""Compare closed-loop results of sim_multistage.py on the same layouts (paired by episode, bootstrap over layouts).

    python g1_4d/compare_ms.py h12v3_80k_n96 h12v3_200k h12v4_200k       (files in runs/ms_eval; the first is the reference)
"""
import json
import os
import sys
from collections import Counter

import numpy as np

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs/ms_eval")


def label(r):
    if r["good"]:
        return "good"
    if r["fell"] or r["lost"] or r["why"]:
        return "fell" if r["fell"] else "lost" if r["lost"] else "refused"
    if r["outcome"] == "kick":
        return "kick ok, a tap missed" if r["goal_err"] <= 45 else "kick off direction"
    return "never kicked" if r["outcome"] == "none" else "kick only " + r["outcome"]


def main():
    R = {k: {r["seed"]: r for r in json.load(open(f"{D}/{k}.json"))["rows"]} for k in sys.argv[1:]}
    rng, ref = np.random.default_rng(0), sys.argv[1]
    for k, q in R.items():
        v = list(q.values())
        t = [r["taps"] for r in v]
        nx = [(a["along"] > .2, b["along"] > .2) for s in t for a, b in zip(s[:-1], s[1:])]
        af = [np.mean([b for a, b in nx if a == g]) if any(a == g for a, _ in nx) else np.nan for g in (True, False)]
        s = [r["kick_speed"] for r in v if r["outcome"] == "kick"]
        print(f"{k:20s} n {len(v)} | good {sum(r['good'] for r in v)} ({np.mean([r['good'] for r in v]):.0%}) | strict kick {len(s)} | "
              f">= 2 m/s {sum(x >= 2 for x in s)} | taps touched {np.mean([x['touched'] for y in t for x in y]):.0%} | next tap good after a "
              f"good tap {af[0]:.0%}, after a bad one {af[1]:.0%} | {dict(Counter(map(label, v)).most_common())}")
        if k != ref:
            c = sorted(set(q) & set(R[ref]))
            for n, f in (("good", lambda r: bool(r["good"])), ("strict kick", lambda r: r["outcome"] == "kick")):
                d = np.array([f(q[i]) * 1. - f(R[ref][i]) for i in c])
                ci = np.percentile(d[rng.integers(0, len(d), (5000, len(d)))].sum(1), [2.5, 97.5])
                print(f"{'':20s} {n} - {ref}: {d.sum():+.0f} of {len(c)}, 95% CI [{ci[0]:+.0f}, {ci[1]:+.0f}]")


if __name__ == "__main__":
    main()
