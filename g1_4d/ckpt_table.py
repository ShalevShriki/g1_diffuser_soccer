"""What gets worse with more training? One line per closed-loop test (runs/ms_eval/*.json, 96 fixed layouts), then early
against late checkpoints of the same models, paired by layout: bootstrap over layouts and the exact sign (McNemar) test.

    python g1_4d/ckpt_table.py            -> runs/overfit/ckpt_table.json
"""
import json
import os
from math import comb

import numpy as np

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
TESTS = {("12D v3", 80): ("h12v3_80k_n96", "h12v3_80k_cl"), ("12D v3", 120): ("h12v3_120k",), ("12D v3", 200): ("h12v3_200k",),
         ("12D v4", 80): ("h12v4_80k", "h12v4_80k_r2"), ("12D v4", 120): ("h12v4_120k",), ("12D v4", 200): ("h12v4_200k",),
         ("14D v4", 40): ("h14v4_40k",), ("14D v4", 80): ("h14v4_80k", "h14v4_80k_vid"), ("14D v4", 120): ("h14v4_120k",),
         ("14D v4", 160): ("h14v4_160k",), ("14D v4", 200): ("h14v4_200k",)}

# layouts that played no part in choosing 80k as the best checkpoint (seeds 78 and 79, 96 each)
NEW = {(m, s): (f"{f}_{s}k_s78", f"{f}_{s}k_s79") for m, f in (("12D v3", "h12v3"), ("12D v4", "h12v4"), ("14D v4", "h14v4")) for s in (80, 200)}
# what fixes it: 14D v4 trained with A moved + turned windows, B cosine + weight decay + dropout, C twice the data, D = C + A + cosine
NEW.update({(m, s): (f"{f}_{s}k_s78", f"{f}_{s}k_s79") for m, f in (("A", "h14v4aug"), ("B", "h14v4reg"), ("C", "h14v5"), ("D", "h14v5aug")) for s in (80, 200)})


def rows(f):
    p = f"{R}/ms_eval/{f}.json"
    return {r["seed"]: r for r in json.load(open(p))["rows"]} if os.path.exists(p) else None


def stats(q):
    v = list(q.values())
    taps = [t for r in v for t in r["taps"]]
    reach = [r for r in v if np.isfinite(r["switch_dist"])]
    return dict(n=len(v), good=sum(r["good"] for r in v), strict=sum(r["outcome"] == "kick" for r in v), reach=len(reach),
                kick_rate=float(np.mean([r["outcome"] == "kick" for r in reach])), taps=len(taps),
                tap_touched=float(np.mean([t["touched"] for t in taps])), tap_good=float(np.mean([t["along"] > 0.2 for t in taps])),
                fell=sum(r["fell"] for r in v), lost=sum(r["lost"] for r in v),
                wrong_switch=sum((p["act"] == 2) != (p["dist"] <= r["thr"]) for r in v for p in r["plans"]),
                plans=sum(len(r["plans"]) for r in v))


def paired(a, b, key):
    """a, b: lists of runs (one per model / repeat pair), each {seed: row}; difference b - a with a layout bootstrap."""
    seeds = sorted(set.intersection(*(set(q) for q in a + b)))
    f = lambda q: np.array([float(bool(key(q[s]))) for s in seeds])  # noqa: E731
    d = np.mean([f(y) - f(x) for x, y in zip(a, b)], 0)
    rng = np.random.default_rng(0)
    ci = np.percentile(d[rng.integers(0, len(d), (20000, len(d)))].mean(1), [2.5, 97.5])
    up = sum(int(((f(y) - f(x)) > 0).sum()) for x, y in zip(a, b))
    dn = sum(int(((f(y) - f(x)) < 0).sum()) for x, y in zip(a, b))
    n, k = up + dn, min(up, dn)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return dict(diff=float(d.mean()), ci=[float(c) for c in ci], better=up, worse=dn, sign_p=float(p))


def compare(Q, out, tag=""):
    ms = sorted({m for m, _ in Q})
    sets = {m: [m] for m in ms}
    sets["all three"] = [m for m in ms if len(m) > 1]
    if "A" in ms:
        sets["A-D"] = list("ABCD")
    for lo, hi in ((80, 200), (80, 120)):
        for name, mm in sets.items():
            if not all(Q.get((m, lo)) and Q.get((m, hi)) for m in mm):
                continue
            a = [x for m in mm for x in Q[(m, lo)] for _ in Q[(m, hi)]]
            b = [y for m in mm for _ in Q[(m, lo)] for y in Q[(m, hi)]]
            for nm, key in (("good", lambda r: r["good"]), ("strict", lambda r: r["outcome"] == "kick")):
                r = paired(a, b, key)
                out["pairs"][f"{tag}{name} {hi}k-{lo}k {nm}"] = r
                print(f"{name:9s} {hi}k - {lo}k {nm:6s}: {r['diff']:+.1%} [{r['ci'][0]:+.1%}, {r['ci'][1]:+.1%}] | layouts better / worse "
                      f"{r['better']}/{r['worse']}, sign test p = {r['sign_p']:.2g}{'' if len(a) == 1 else ' (pairs are not independent)'}")


def main():
    out = dict(tests=[], new=[], pairs={})
    Q = {k: [q for q in map(rows, v) if q] for k, v in TESTS.items()}
    N = {k: [q for q in map(rows, v) if q] for k, v in NEW.items()}
    for dst, T in (("tests", Q), ("new", N)):
        print("== layouts of seed 77" if dst == "tests" else "== new layouts, seeds 78 and 79")
        for (m, s), qs in T.items():
            for q in qs:
                t = stats(q)
                out[dst].append(dict(model=m, steps=s, seed=min(q) // 10 ** 6, **t))
                print(f"{m} {s:3d}k | good {t['good']:2d}/{t['n']} | strict kick {t['strict']:2d} | reached the kick {t['reach']:2d}, of these kicked "
                      f"{t['kick_rate']:.0%} | taps touched {t['tap_touched']:.0%}, forward {t['tap_good']:.0%} ({t['taps']}) | fell {t['fell']} "
                      f"lost {t['lost']} | wrong switch {t['wrong_switch']}/{t['plans']}")
        # new layouts: the two seeds are different layouts, so they are joined to one test of 192
        compare(T if dst == "tests" else {k: [{i: r for q in qs for i, r in q.items()}] for k, qs in T.items() if qs}, out, "" if dst == "tests" else "new ")
    os.makedirs(f"{R}/overfit", exist_ok=True)
    json.dump(out, open(f"{R}/overfit/ckpt_table.json", "w"), indent=1)


if __name__ == "__main__":
    main()
