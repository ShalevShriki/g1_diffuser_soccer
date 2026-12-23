"""Which part loses the tap? One tap per layout, the same recorded layouts for every arm, simulated with CF-Track:

  rec53    the recorded 53D reference itself (decoder + tracker only)
  rec_mlp  the recorded path expanded by the MLP (+ MLP)
  <name>   the diffusion's plan for the same start and goal (+ diffusion)

    python g1_4d/tap_test.py plan --n 60 --out runs/tap_test/plans.npz --dfu h12=RUN_DIR:EPOCH:MLP [...]   (compdfu env)
    python g1_4d/tap_test.py sim --plans runs/tap_test/plans.npz --workers 8                               (omnicontact env)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DK = os.path.expanduser("~/g1_diffusion/data/dribble_kick/dk2_0.npz")          # not in the training data of the v2 models


def recorded(n, seed=0):
    from g1_4d.build_multistage_data import heal_resets
    from g1_4d.se2 import stable_heading
    d = np.load(DK)
    O, L, F, P = d["observations"], d["ep_length"], d["phase"], d["piece"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    for i in np.random.default_rng(seed).permutation(np.flatnonzero(d["ep_good"]))[:n]:
        s = slice(st[i], st[i] + L[i])
        x = O[s].copy()
        x[:, 3:5] = stable_heading(x)
        yield int(d["ep_seed"][i]), float(d["ep_switch_thr"][i]), d["ep_goal"][i][:2], heal_resets(x, F[s], P[s])[::5]


def cmd_plan(a):
    from g1_4d.expander import Expander
    from g1_4d.features import touch_steps
    from g1_4d.ms_server import ClosedLoop, cut_point
    from g1_4d.planner_ms_desc import COLS
    R = list(recorded(a.n))
    E = Expander(a.mlp, contact_mode="plan")
    arms = {"rec53": [], "rec_mlp": []}
    for _, _, g, x in R:
        z = np.c_[x, np.zeros((len(x), 6))][:, list(COLS)]
        ts = touch_steps(z[:, 2:4], z[:, :2])
        c = cut_point(z, ts[0], ts[1] if len(ts) > 1 else -1, True)
        arms["rec53"].append(x[:c])
        arms["rec_mlp"].append(E.expand(x[:c, list(E.cfg_plan_cols)], x[0]))
    for spec in a.dfu:
        name, rest = spec.split("=", 1)
        run, ep, mlp = rest.split(":")
        cl = ClosedLoop(os.path.abspath(run), os.path.abspath(mlp), ep, 32)
        for k, v in json.loads(a.set).items():
            setattr(cl if hasattr(cl, k) else cl.pl, k, v)
        arms[name] = []
        for _, thr, g, x in R:
            try:
                arms[name].append(cl.step(x[0], g, thr, 0, x[0, 11:13])["plan"])
            except ValueError:
                arms[name].append(np.zeros((0, 53)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, seed=[r[0] for r in R], thr=[r[1] for r in R], goal=np.array([r[2] for r in R]), arms=list(arms),
             **{f"plan_{k}": np.array(v + [None], dtype=object)[:-1] for k, v in arms.items()})
    print(f"[tap_test] {len(R)} layouts, arms {list(arms)} -> {a.out}")


def _tap(job):
    import g1_4d.sim_multistage as sm
    sm.ask = lambda port, **q: dict(plan=job["plan"], plan10=np.zeros((1, 10)), act=1, votes=1.0)
    r = sm._safe(job)
    real = {}
    if "_arrays" in r:                               # where the robot really is when the plan touches the ball
        X, P = r["_arrays"]["states"], r["_arrays"]["pelvis_sim"]
        c = np.flatnonzero(X[:, 16:18].max(1) > 0.5)
        if len(c):
            t, g = int(c[0]), np.asarray(job["goal_check"], float) - X[0, 11:13]
            u = g / np.linalg.norm(g)
            n, b = np.array([-u[1], u[0]]), X[0, 11:13]
            for k, q in (("ref", X[t, :2]), ("real", P[t, :2])):
                real[k] = [float((b - q) @ u), float((b - q) @ n)]
            real["lag"] = float(np.linalg.norm(X[t, :2] - P[t, :2]))
            real["t"] = t / 50
            real["speed"] = float(np.linalg.norm(X[t, :2] - X[max(0, t - 25), :2]) / 0.5)
    return dict(arm=job["arm"], i=job["i"], real=real, error=r.get("error", ""), why=r.get("why", ""), fell=bool(r.get("fell")),
                tap=(r.get("taps") or [dict(touched=False, moved=0.0, along=0.0)])[0],
                touch_at=float(r.get("first_touch", -1)))


def cmd_sim(a):
    import multiprocessing as mp
    z = np.load(a.plans, allow_pickle=True)
    jobs = [dict(arm=str(k), i=i, ep_id=i, seed=int(z["seed"][i]), thr=float(z["thr"][i]), extra=2.0, port=0, max_plans=1,
                 plan=np.asarray(z[f"plan_{k}"][i], np.float32), goal_check=z["goal"][i])
            for k in z["arms"] for i in range(len(z["seed"])) if len(z[f"plan_{k}"][i])]
    from g1_4d.sim_multistage import layout
    err = max(np.linalg.norm(layout(j)[1] - j["goal_check"]) for j in jobs)
    assert err < 1e-3, f"layouts do not match the recordings ({err:.3f} m)"
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_tap, jobs, chunksize=4)
    n = len(z["seed"])
    for k in z["arms"]:
        q = [r for r in res if r["arm"] == str(k)]
        t = [r["tap"] for r in q]
        print(f"[tap_test] {k:10s} of {n} taps: touched {sum(x['touched'] for x in t) / n:4.0%} | moved > 0.2 m "
              f"{sum(x['moved'] > 0.2 for x in t) / n:4.0%} | > 0.2 m toward the goal {sum(x['along'] > 0.2 for x in t) / n:4.0%} | "
              f"toward the goal p50 {np.median([x['along'] for x in t]):.2f} m | fell {sum(r['fell'] for r in q)} | refused "
              f"{n - len(q) + sum(bool(r['why']) for r in q)} {[r['why'] for r in q if r['why']][:1]} | errors {sum(bool(r['error']) for r in q)}")
        for r in [r for r in q if r["error"]][:1]:
            print(r["error"])
    json.dump(res, open(os.path.splitext(a.plans)[0] + "_sim.json", "w"), default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--mlp", default="runs/mlp6d_taps_aug8/mlp.npz")
    p.add_argument("--dfu", nargs="*", default=[])
    p.add_argument("--set", default="{}", help='server or planner attributes, e.g. {"pin_reach": 0.45}')
    p.add_argument("--out", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--plans", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    (cmd_plan if a.cmd == "plan" else cmd_sim)(a)
