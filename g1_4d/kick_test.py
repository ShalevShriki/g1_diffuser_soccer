"""Which part loses the kick? One kick per start, the same recorded starts for every arm, simulated with CF-Track (tap_test.py for
the kick). Starts = the moment a recorded dribble -> kick episode (held_plain.npz, good ones, in no training file) begins its kick; the robot
stands there in the default pose, the ball lies still.

  rec53    the recorded 53D reference itself (decoder + tracker only)
  rec_<m>  the recorded path expanded by MLP <m> (+ MLP)
  <name>   the diffusion's plan for the same start and goal (+ diffusion)

    python g1_4d/kick_test.py plan --n 200 --out runs/tap_test/kick_plans.npz --mlps taps=runs/mlp6d_taps_aug8/mlp.npz \\
        --dfu old80=RUN_DIR:EPOCH:MLP[:free] [...]                                                (compdfu env)
    python g1_4d/kick_test.py sim --plans runs/tap_test/kick_plans.npz --workers 8          (omnicontact env)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HELD = os.path.expanduser("~/g1_diffusion/data/dribble_kick/held_plain.npz")


def recorded(n, seed=0):
    """(episode seed, goal xy, 10 Hz states from the start of the kick), robot at (0, 0) facing +x in the first state."""
    from g1_4d.build_multistage_data import heal_resets
    from g1_4d.se2 import _rot, pose_T, stable_heading, to_frame
    d = np.load(HELD)
    O, L, F, P = d["observations"], d["ep_length"], d["phase"], d["piece"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    for i in np.random.default_rng(seed).permutation(np.flatnonzero(d["ep_good"]))[:n]:
        s = slice(st[i], st[i] + L[i])
        x = O[s].copy()
        x[:, 3:5] = stable_heading(x)
        x = heal_resets(x, F[s], P[s])
        k = int(d["ep_switch_tick"][i])
        v = np.linalg.norm(x[5:, :2] - x[:-5, :2], axis=1)
        a = max(0, k - 25)
        k = a + int(np.argmin(v[a:k + 5]))                           # the calmest moment around the switch
        T = pose_T(x[k])
        yield int(d["ep_seed"][i]), _rot(d["ep_goal"][i][:2].astype(float) - T[1], -T[0]), to_frame(x[k:], T).astype(np.float32)[::5]


def cmd_plan(a):
    from g1_4d.expander import Expander
    from g1_4d.features import touch_steps
    from g1_4d.ms_server import ClosedLoop, cut_point
    R, skipped = [], 0
    for sd, g, x in recorded(a.n):
        ts = touch_steps(x[:, 11:13], x[:, :2])
        if not ts:
            skipped += 1
            continue
        R.append((sd, g, x, cut_point(x[:, [0, 1, 11, 12]], ts[0], -1, False)))
    arms = {"rec53": [x[:c] for _, _, x, c in R]}
    for spec in a.mlps:
        name, path = spec.split("=")
        E = Expander(path, contact_mode="plan")
        arms[f"rec_{name}"] = [E.expand(x[:c, list(E.cfg_plan_cols)], x[0]) for _, _, x, c in R]
    for spec in a.dfu:
        name, rest = spec.split("=", 1)
        run, ep, mlp, *opt = rest.split(":")
        cl = ClosedLoop(os.path.abspath(run), os.path.abspath(mlp), ep, 32, switch="rule", free_ball="free" in opt)
        arms[name] = []
        for _, g, x, _ in R:
            try:
                arms[name].append(cl.step(x[0], g, 4.0, 0, x[0, 11:13])["plan"])      # "rule": always the kick here
            except ValueError:
                arms[name].append(np.zeros((0, 53)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, seed=[r[0] for r in R], goal=np.array([r[1] for r in R]), ball=np.array([r[2][0, 11:13] for r in R]), arms=list(arms),
             **{f"plan_{k}": np.array(list(v) + [None], dtype=object)[:-1] for k, v in arms.items()})
    print(f"[kick_test] {len(R)} starts ({skipped} without a touch), ball {np.median([np.linalg.norm(r[2][0, 11:13]) for r in R]):.2f} m away, goal "
          f"{np.median([np.linalg.norm(r[1] - r[2][0, 11:13]) for r in R]):.2f} m from the ball, arms {list(arms)} -> {a.out}")


def _kick(job):
    import g1_4d.sim_multistage as sm
    b, g = np.asarray(job["ball"], float), np.asarray(job["goal"], float)
    sm.layout = lambda j: (b, g, float(np.arctan2(*(g - b)[::-1])))
    sm.ask = lambda port, **q: dict(plan=job["plan"], plan10=np.zeros((1, 10)), act=2, votes=1.0)
    r = sm._safe(job)
    return dict(arm=job["arm"], i=job["i"], error=r.get("error", ""), why=r.get("why", ""), fell=bool(r.get("fell")), outcome=r.get("outcome", "error"),
                speed=float(r.get("kick_speed", 0.0)), goal_err=float(r.get("goal_err", 180.0)), good=bool(r.get("good")))


def cmd_sim(a):
    import multiprocessing as mp
    z = np.load(a.plans, allow_pickle=True)
    n = min(len(z["seed"]), a.n or 10 ** 9)
    jobs = [dict(arm=str(k), i=i, ep_id=i, seed=int(z["seed"][i]), thr=4.0, extra=2.0, port=0, max_plans=1, ball=z["ball"][i], goal=z["goal"][i],
                 plan=np.asarray(z[f"plan_{k}"][i], np.float32)) for k in z["arms"] for i in range(n) if len(z[f"plan_{k}"][i])]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=40) as pool:
        res = pool.map(_kick, jobs, chunksize=4)
    rng = np.random.default_rng(0)
    base = None
    for k in z["arms"]:
        q = {r["i"]: r for r in res if r["arm"] == str(k)}
        y = np.array([q[i]["outcome"] == "kick" if i in q else False for i in range(n)], float)
        base = y if base is None else base
        c = np.percentile((y - base)[rng.integers(0, n, (10000, n))].mean(1), [2.5, 97.5])
        o = [r["outcome"] for r in q.values()]
        print(f"[kick_test] {k:14s} of {n}: strict kick {y.mean():4.0%} (- rec53 {(y - base).mean():+.0%} [{c[0]:+.0%}, {c[1]:+.0%}]) | touch {o.count('touch')} miss "
              f"{o.count('miss')} | ball speed p50 {np.median([r['speed'] for r in q.values()]):.2f} | good {sum(r['good'] for r in q.values()) / n:.0%} | fell "
              f"{sum(r['fell'] for r in q.values())} | refused {n - len(q) + sum(bool(r['why']) for r in q.values())} | errors {sum(bool(r['error']) for r in q.values())}")
        for r in [r for r in q.values() if r["error"]][:1]:
            print(r["error"])
    json.dump(res, open(os.path.splitext(a.plans)[0] + "_sim.json", "w"), default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--mlps", nargs="*", default=["taps=runs/mlp6d_taps_aug8/mlp.npz"])
    p.add_argument("--dfu", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--plans", required=True)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    (cmd_plan if a.cmd == "plan" else cmd_sim)(a)
