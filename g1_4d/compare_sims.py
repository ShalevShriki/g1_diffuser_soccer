"""Kick counts over repeated sim runs, and paired differences between arms (bootstrap over problems).

    python g1_4d/compare_sims.py "runs/full_eval/sim_dims?_r*.json" 4d:6d 4d:8d
"""
import glob
import json
import sys

import numpy as np


def is_kick(x):
    return x["outcome"] == "kick"


R = {}
for f in sorted(glob.glob(sys.argv[1])):
    for x in json.load(open(f))["rows"]:
        R.setdefault(x["key"][0], {}).setdefault(f, []).append(x)
for a, runs in R.items():
    n = lambda fn: [sum(bool(fn(x)) for x in rows) for rows in runs.values()]  # noqa: E731
    h = [abs(x["heading_err"]) for rows in runs.values() for x in rows if is_kick(x)]
    print(f"{a:17s} kicks {n(is_kick)} mean {np.mean(n(is_kick)):.1f} | <30deg "
          f"{np.mean(n(lambda x: is_kick(x) and abs(x['heading_err']) <= 30)):.1f} | >=2m/s "
          f"{np.mean(n(lambda x: is_kick(x) and x['kick_speed'] >= 2)):.1f} | touch {np.mean(n(lambda x: x['outcome'] == 'touch')):.1f}"
          f" | miss {np.mean(n(lambda x: x['outcome'] == 'miss')):.1f} | rej {np.mean(n(lambda x: x['fallback'])):.1f}"
          f" | aim p50 {np.median(h):.0f}")


def rate(a):
    d = {}
    for rows in R[a].values():
        for x in rows:
            d.setdefault(x["key"][1], []).append(is_kick(x))
    return np.array([np.mean(d[k]) for k in sorted(d)])


rng = np.random.default_rng(0)
for pair in sys.argv[2:]:
    a, b = pair.split(":")
    d = rate(a) - rate(b)
    bs = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(5000)]
    print(f"{a} - {b}: {d.sum():+.1f} kicks, 95% CI over problems [{np.percentile(bs, 2.5):+.0f}, {np.percentile(bs, 97.5):+.0f}]")
