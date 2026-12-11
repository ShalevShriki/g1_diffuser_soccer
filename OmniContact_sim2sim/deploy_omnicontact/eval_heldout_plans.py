"""Offline check of the diffusion planner on held-out recorded kicks (no simulation).

For each episode: plan from the episode's first state to its goal, then compare the plan
with what was recorded (both at 10 Hz):
    kick         the plan has a foot-ball contact
    ball_dir     angle between the plan's ball motion after its kick and the direction to the goal
    pelvis_ade   mean pelvis-xy distance plan vs recording over the common length
    drift        how far the plan's ball moves before the kick (lying-still balls only)

    python deploy_omnicontact/eval_heldout_plans.py ~/g1_diffusion/data/g1soccer_kick_big_heldout.npz \
        --planner-addr 127.0.0.1:5555 --n 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from policy.omnicontact import dfu_state as S  # noqa: E402
from policy.omnicontact.DFgen_client import PlannerClient  # noqa: E402

LFOOT, RFOOT = 16, 17


def angle(v, g):
    a = np.arctan2(v[1], v[0]) - np.arctan2(g[1], g[0])
    return float(abs(np.degrees((a + np.pi) % (2 * np.pi) - np.pi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--planner-addr", default="127.0.0.1:5555")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--n-comp", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = np.load(os.path.expanduser(args.data))
    L = d["ep_length"]
    st = np.concatenate([[0], np.cumsum(L)[:-1]])
    fs = int(d["frame_skip"])
    eps = np.random.default_rng(args.seed).permutation(len(L))[:args.n]
    c = PlannerClient(args.planner_addr, timeout=300, n_comp=args.n_comp)
    print("[eval] server", c.ping())
    rows = []
    for e in eps:
        rec = d["observations"][st[e]:st[e] + L[e]][::fs]
        start, goal = rec[0].astype(np.float32), np.asarray(d["ep_goal"][e], np.float32)
        row = dict(ep=int(e), source=str(d["ep_source"][e]) if "ep_source" in d else "?",
                   clip=str(d["ep_clip"][e]) if "ep_clip" in d else "",
                   ball_speed0=round(float(np.linalg.norm(start[S.BALL_VEL])), 2))
        try:
            plan = np.asarray(c.plan(start, goal, "kickball"))
        except Exception as ex:  # noqa: BLE001
            row["error"] = str(ex)[:200]
            rows.append(row)
            print(row)
            continue
        hit = np.flatnonzero((plan[:, [LFOOT, RFOOT]] > 0.5).any(1))
        rec_hit = np.flatnonzero((rec[:, [LFOOT, RFOOT]] > 0.5).any(1))
        row.update(kick=bool(len(hit)), plan_kick_step=int(hit[0]) if len(hit) else -1,
                   rec_kick_step=int(rec_hit[0]) if len(rec_hit) else -1)
        n = min(len(plan), len(rec))
        row["pelvis_ade_m"] = round(float(np.linalg.norm(plan[:n, :2] - rec[:n, :2], axis=1).mean()), 3)
        g = goal[:2] - start[11:13]
        if len(hit):
            k0 = int(hit[0])
            v = plan[min(k0 + 15, len(plan) - 1), 11:13] - plan[k0, 11:13]
            row["ball_dir_err_deg"] = round(angle(v, g), 1) if np.linalg.norm(v) > 0.05 else 180.0
            if row["ball_speed0"] < 0.2 and k0 > 0:
                row["drift_m"] = round(float(np.linalg.norm(plan[:k0, 11:13] - start[11:13], axis=1).max()), 3)
        if len(rec_hit):
            k1 = int(rec_hit[0])
            v = rec[min(k1 + 15, len(rec) - 1), 11:13] - rec[k1, 11:13]
            row["rec_ball_dir_err_deg"] = round(angle(v, g), 1) if np.linalg.norm(v) > 0.05 else 180.0
        rows.append(row)
        print(json.dumps(row), flush=True)

    ok = [r for r in rows if "error" not in r]
    med = lambda k: float(np.median([r[k] for r in ok if k in r])) if any(k in r for r in ok) else None  # noqa: E731
    summary = dict(n=len(rows), errors=len(rows) - len(ok), kick=sum(r["kick"] for r in ok),
                   ball_dir_err_deg_median=med("ball_dir_err_deg"),
                   ball_dir_within_30deg=sum(r.get("ball_dir_err_deg", 999) <= 30 for r in ok),
                   rec_ball_dir_err_deg_median=med("rec_ball_dir_err_deg"),
                   pelvis_ade_m_median=med("pelvis_ade_m"), drift_m_median=med("drift_m"))
    print("[eval] summary", json.dumps(summary))
    if args.out:
        with open(os.path.expanduser(args.out), "w") as f:
            json.dump(dict(summary=summary, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
