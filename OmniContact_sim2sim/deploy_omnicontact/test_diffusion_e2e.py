"""End-to-end test: diffusion planner server -> decoder -> CFtrack, on random kick problems.

Needs a running planner server (comp_diffuser_release/diffuser/g1_soccer/g1_planner_server.py).

    python deploy_omnicontact/test_diffusion_e2e.py --planner-addr 127.0.0.1:5555 --n 8
    # force replanning: push the ball 0.4 m sideways 3 s into the approach
    python deploy_omnicontact/test_diffusion_e2e.py --planner-addr 127.0.0.1:5555 --n 8 --replan --push-at 3.0 --push-dist 0.4
    # stitched plans (K=2 segments)
    python deploy_omnicontact/test_diffusion_e2e.py --planner-addr 127.0.0.1:5555 --n 8 --n-comp 2

Each problem is also run with plain CFgen (same ball, goal and push) for comparison.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = Path(__file__).resolve().parent


def run_one(job: dict) -> dict:
    sys.path.insert(0, str(DEPLOY))
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import mujoco
    import run_skill_omnicontact as rs

    ball, goal = job["ball"], job["goal"]
    argv = ["e2e", "--reference-source", job["source"], "--task", "kickball",
            "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}", "--goal-pos", f"{goal[0]:.4f}", f"{goal[1]:.4f}",
            "--headless", "--stop-when-done", "--disable-replan"]
    if job.get("rolling_friction") is not None:
        argv += ["--ball-rolling-friction", str(job["rolling_friction"])]
    if job["source"] == "Diffusion":
        argv += ["--planner-addr", job["planner_addr"], "--planner-timeout", "120"]
        if job.get("n_comp") is not None:
            argv += ["--dfu-n-comp", str(job["n_comp"])]
        if job.get("replan"):
            argv += ["--dfu-replan"] + (["--dfu-replan-blocking"] if job.get("replan_blocking") else [])
    old = sys.argv
    sys.argv = argv
    try:
        r = rs.OmniContactRunner(rs.parse_args())
    finally:
        sys.argv = old
    r._prepare_episode()
    m, d, pol = r.m, r.d, r.policy
    bid = m.body("ball").id
    gid = m.geom("ball_geom").id
    qadr = int(m.jnt_qposadr[m.body_jntadr[bid]])
    root = m.body("pelvis").rootid
    start = d.xpos[bid].copy()
    info0 = {k: v for k, v in dict(getattr(pol, "dfu_last_info", {}) or {}).items() if k != "generator"}
    plan_len = int(len(getattr(pol, "dfu_last_plan", []))) if getattr(pol, "dfu_last_plan", None) is not None else 0
    push_tick = int(job["push_at"] * 50) if job.get("push_at") else -1
    pushed_to = None
    touched, minz, tick = False, 9.0, 0
    for k in range(int(40.0 / m.opt.timestep)):
        if k % r.control_decimation == 0:
            if tick == push_tick:
                g = np.asarray(goal) - start[:2]
                side = np.array([-g[1], g[0]]) / (np.linalg.norm(g) + 1e-9)
                d.qpos[qadr:qadr + 2] = d.qpos[qadr:qadr + 2] + job["push_dist"] * side
                mujoco.mj_forward(m, d)
                pushed_to = d.qpos[qadr:qadr + 2].copy()
            r._run_policy_tick()
            r._handle_policy_tick_postprocess()
            tick += 1
            if r._should_stop_when_done():
                break
        d.ctrl[:] = r._pd_control()
        mujoco.mj_step(m, d)
        minz = min(minz, float(d.qpos[2]))
        if not touched:
            for c in d.contact[:d.ncon]:
                if gid in (c.geom1, c.geom2):
                    other = c.geom2 if c.geom1 == gid else c.geom1
                    if m.body_rootid[m.geom_bodyid[other]] == root:
                        touched = True
                        break
    kick_from = pushed_to if pushed_to is not None else start[:2]
    end = d.xpos[bid].copy()
    disp = end[:2] - kick_from
    gdir = np.asarray(goal) - kick_from
    heading = None
    if np.linalg.norm(disp) > 0.05:
        a = np.arctan2(disp[1], disp[0]) - np.arctan2(gdir[1], gdir[0])
        heading = float(np.degrees((a + np.pi) % (2 * np.pi) - np.pi))
    rp = getattr(pol, "dfu_replanner", None)
    return dict(
        ep=job["ep"], source=job["source"], touched=touched, fell=minz < 0.45, heading_err=heading,
        ball_moved=float(np.linalg.norm(disp)), fallbacks=int(getattr(pol, "dfu_fallbacks", 0)),
        first_plan=dict(ok=info0.get("ok"), reason=info0.get("reason"), aim_err=info0.get("aim_err_deg"),
                        params=info0.get("params_used"), plan_steps=plan_len),
        replans=None if rp is None else dict(requested=rp.n_requests, applied=rp.n_applied,
                                             rejected=rp.n_rejected, log=rp.log),
    )


def safe(job):
    try:
        return run_one(job)
    except Exception:
        return dict(ep=job["ep"], source=job["source"], error=traceback.format_exc())


def summarize(rows, source):
    rs_ = [r for r in rows if r.get("source") == source and "error" not in r]
    h = [abs(r["heading_err"]) for r in rs_ if r["heading_err"] is not None]
    return dict(source=source, n=len(rs_), touched=sum(r["touched"] for r in rs_), fell=sum(r["fell"] for r in rs_),
                fallbacks=sum(r["fallbacks"] for r in rs_),
                median_abs_heading_err=float(np.median(h)) if h else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner-addr", default="127.0.0.1:5555")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-comp", type=int, default=None)
    ap.add_argument("--replan", action="store_true")
    ap.add_argument("--replan-blocking", action="store_true",
                    help="simulation waits for each replan (parallel test sims run faster than real time, so background replans arrive seconds late)")
    ap.add_argument("--push-at", type=float, default=0.0, help="seconds after start to push the ball sideways (0 = no push)")
    ap.add_argument("--push-dist", type=float, default=0.4)
    ap.add_argument("--no-cfgen", action="store_true")
    ap.add_argument("--ball-rolling-friction", type=float, default=None,
                    help="ball rolling friction (0.0175 = the human data's ~1 m/s^2 slow-down; default: scene as is)")
    ap.add_argument("--from-dataset", default="", help="take ball/goal of the first --n episodes of this recorded .npz")
    ap.add_argument("--out", default=str(Path.home() / "g1_diffusion" / "e2e_results.json"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    data = np.load(args.from_dataset) if args.from_dataset else None
    jobs = []
    for i in range(args.n):
        if data is not None:
            ball, goal = data["ep_ball_start"][i][:2].astype(float), data["ep_goal"][i][:2].astype(float)
        else:
            r, th = rng.uniform(0.8, 2.5), rng.uniform(-np.pi, np.pi)
            ball = r * np.array([np.cos(th), np.sin(th)])
            dist, phi = rng.uniform(1.5, 4.0), rng.uniform(-np.pi, np.pi)
            goal = ball + dist * np.array([np.cos(phi), np.sin(phi)])
        base = dict(ep=i, ball=ball.tolist(), goal=goal.tolist(), push_at=args.push_at, push_dist=args.push_dist,
                    rolling_friction=args.ball_rolling_friction)
        jobs.append(dict(base, source="Diffusion", planner_addr=args.planner_addr, n_comp=args.n_comp, replan=args.replan,
                         replan_blocking=args.replan_blocking))
        if not args.no_cfgen:
            jobs.append(dict(base, source="CFgen"))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(safe, jobs)
    for row in sorted(rows, key=lambda x: (x["ep"], x["source"])):
        if "error" in row:
            print(f"[{row['source']}] ep {row['ep']} ERROR\n{row['error']}")
        else:
            print(json.dumps(row, default=str))
    summ = [summarize(rows, "Diffusion")] + ([] if args.no_cfgen else [summarize(rows, "CFgen")])
    for s in summ:
        print("SUMMARY", json.dumps(s))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(args=vars(args), summary=summ, rows=rows), f, indent=1, default=str)


if __name__ == "__main__":
    main()
