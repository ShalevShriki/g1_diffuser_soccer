"""Simulator experiment (doc §7, step 3): recorded 4D -> MLP -> CF-Track, against the baselines.

For each new random problem (ball lying still, unseen seed):
  A) CFgen kick, recorded as 53D states               (scripted reference, the baseline)
  B) A's recording as a perfect 53D plan -> DFgen_direct -> CF-Track    (upper bound of any 53D plan)
  C) only A's 4D path (pelvis xy, ball xy) + start state -> MLP -> 53D plan -> DFgen_direct -> CF-Track
If C is close to B, the four coordinates carry enough to execute the kick.

Run in the omnicontact env (numpy-only MLP inference):
    python g1_4d/sim_eval.py runs/mlp_v1/mlp.npz --n 32 --workers 8 --out runs/mlp_v1/sim_eval.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(OC, "deploy_omnicontact"))
sys.path.insert(0, OC)
os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")


def _run(job):
    from record_kick_dataset import _safe_run
    return _safe_run(job)


def heading_err(r):
    disp = r["ball_end"][:2] - r["ball_start"][:2]
    if np.linalg.norm(disp) < 0.05:
        return None
    g = r["goal"][:2] - r["ball_start"][:2]
    a = np.arctan2(disp[1], disp[0]) - np.arctan2(g[1], g[0])
    return float(np.degrees((a + np.pi) % (2 * np.pi) - np.pi))


def summary(rs, name):
    errs = [e for e in (heading_err(r) for r in rs) if e is not None]
    return dict(name=name, n=len(rs), touched=int(sum(r["touched"] for r in rs)),
                fell=int(sum(r["fell"] for r in rs)), fallbacks=int(sum(r.get("dfu_fallbacks", 0) for r in rs)),
                ball_moved=len(errs),
                median_abs_heading_err_deg=float(np.median(np.abs(errs))) if errs else None,
                median_ball_speed_end=float(np.median([r["ball_speed_end"] for r in rs])) if rs else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mlp")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=911)
    ap.add_argument("--rolling-friction", type=float, default=0.0175)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from g1_4d.expander import Expander
    from g1_4d.state4d import FRAME_SKIP, IDX_4D, PLAN_HZ

    base = dict(task="kickball", randomize_kick=True, max_seconds=25.0, xml_path=None, policy=None,
                state_format="full", rolling_friction=args.rolling_friction)
    ctx = mp.get_context("spawn")
    jobs_a = [dict(base, ep_id=i, seed=args.seed * 100003 + i) for i in range(args.n)]
    with ctx.Pool(args.workers) as pool:
        res_a = [r for r in pool.map(_run, jobs_a) if "error" not in r]

    exp = Expander(args.mlp)
    jobs_b, jobs_c, plans = [], [], {}
    for r in res_a:
        full = r["states"][::FRAME_SKIP]
        common = dict(base, ep_id=r["ep_id"], seed=r["seed"], ball=r["ball_xy"], goal=r["goal"][:2],
                      dfu_mode="direct", plan_hz=PLAN_HZ)
        jobs_b.append(dict(common, plan=full))
        mlp_plan = exp.expand(full[:, list(exp.cfg_plan_cols)], full[0], foot=1 if exp.cfg.use_foot else -1)  # CFgen kicks: right foot
        plans[r["ep_id"]] = mlp_plan
        jobs_c.append(dict(common, plan=mlp_plan))
    with ctx.Pool(args.workers) as pool:
        res_b = [r for r in pool.map(_run, jobs_b) if "error" not in r]
        res_c = [r for r in pool.map(_run, jobs_c) if "error" not in r]

    rows = []
    by_b = {r["ep_id"]: r for r in res_b}
    by_c = {r["ep_id"]: r for r in res_c}
    for a in res_a:
        b, c = by_b.get(a["ep_id"]), by_c.get(a["ep_id"])
        rows.append(dict(ep=a["ep_id"], A=(a["touched"], heading_err(a)),
                         B=(b["touched"], heading_err(b)) if b else None,
                         C=(c["touched"], heading_err(c), c.get("dfu_info", {}).get("reason")) if c else None))
    out = dict(args=vars(args), A=summary(res_a, "A: CFgen"), B=summary(res_b, "B: perfect 53D plan"),
               C=summary(res_c, "C: recorded 4D -> MLP"), rows=rows)
    for k in "ABC":
        print(json.dumps(out[k]), flush=True)
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1, default=str)
        np.savez_compressed(os.path.splitext(args.out)[0] + "_plans.npz", **{str(k): v for k, v in plans.items()})


if __name__ == "__main__":
    main()
