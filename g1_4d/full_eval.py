"""Full pipeline test: a real planner makes the plan (no recorded plans), CF-Track executes it in MuJoCo.

Three stages (two conda envs, so plans are made offline and stored):
  1. problems  (omnicontact env)  random kick problems (robot standing at the origin, ball 0.8-2.5 m away,
                                   goal 1.5-4 m from the ball, same sampler and seeds as record_kick_dataset):
                                   the exact 53D start state the simulator would send to a planner + goal
  2. plan      (compdfu env, GPU) one planner over all problems -> plans (H, 53)
                 --planner 4d   : 4D CompDiffuser + reference MLP (Planner4D, --contact-mode mlp|plan)
                 --planner 53d  : whole-body 53D CompDiffuser (G1Planner, the other session's model)
  3. sim       (omnicontact env)  every plan file + the scripted CFgen kick on the same problems, scored by
                                   REAL kicks (kick_outcome.py) and whether the ball goes toward the goal

    conda activate omnicontact
    python g1_4d/full_eval.py problems --n 128 --out runs/full_eval/problems.npz
    conda activate compdfu_ogb_release
    python g1_4d/full_eval.py plan --problems runs/full_eval/problems.npz --planner 4d --run-dir <4D run> \
        --mlp runs/mlp_gen_right/mlp.npz --contact-mode plan --out runs/full_eval/plans_4d.npz
    python g1_4d/full_eval.py plan --problems runs/full_eval/problems.npz --planner 53d --run-dir <53D run> \
        --out runs/full_eval/plans_53d.npz
    conda activate omnicontact
    python g1_4d/full_eval.py sim --problems runs/full_eval/problems.npz \
        --plans 4d=runs/full_eval/plans_4d.npz 53d=runs/full_eval/plans_53d.npz --out runs/full_eval/sim.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
CD = os.path.join(ROOT, "comp_diffuser_release")
sys.path.insert(0, ROOT)
os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")
BASE = dict(task="kickball", randomize_kick=True, max_seconds=25.0, xml_path=None, policy=None,
            state_format="full", rolling_friction=0.0175)


def _oc_paths():
    sys.path.insert(0, os.path.join(OC, "deploy_omnicontact"))
    sys.path.insert(0, OC)


def sample_problem(seed):
    """Same draws as record_kick_dataset._sample_episode (robot at the origin)."""
    rng = np.random.default_rng(seed)
    r, th = rng.uniform(0.8, 2.5), rng.uniform(-np.pi, np.pi)
    ball = r * np.array([np.cos(th), np.sin(th)])
    dist, phi = rng.uniform(1.5, 4.0), rng.uniform(-np.pi, np.pi)
    goal = ball + dist * np.array([np.cos(phi), np.sin(phi)])
    return ball, goal


def _start_state(seed):
    """The 53D start state DFgen_reference would send to the planner for this problem."""
    _oc_paths()
    os.chdir(OC)
    import run_skill_omnicontact as rs
    from policy.omnicontact import dfu_state
    ball, goal = sample_problem(seed)
    argv = ["problems", "--reference-source", "CFgen", "--task", "kickball",
            "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}", "--goal-pos", f"{goal[0]:.4f}", f"{goal[1]:.4f}",
            "--headless", "--stop-when-done", "--disable-replan", "--seed", str(seed % (2**31))]
    old = sys.argv
    sys.argv = argv
    try:
        r = rs.OmniContactRunner(rs.parse_args())
        r._prepare_episode()
    finally:
        sys.argv = old
    pol = r.policy
    start = dfu_state.full_state_from_sim(pol.state_cmd, pol._get_fk_info(), None)
    return dict(seed=seed, start=np.asarray(start, np.float32), goal=np.asarray(pol.goal_pos, np.float32).reshape(3),
                ball=ball, goal_xy=goal)


def cmd_problems(a):
    seeds = [a.seed * 100003 + i for i in range(a.n)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_start_state, seeds)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, seed=np.array([r["seed"] for r in res]), start=np.stack([r["start"] for r in res]),
             goal=np.stack([r["goal"] for r in res]), ball=np.stack([r["ball"] for r in res]),
             goal_xy=np.stack([r["goal_xy"] for r in res]))
    print(f"[full_eval] {len(res)} problems -> {a.out}")


def cmd_plan(a):
    sys.path.insert(0, CD)
    sys.path.insert(0, os.path.join(CD, "diffuser", "g1_soccer"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    import torch
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    P = np.load(a.problems)
    if a.planner == "4d":
        from g1_4d.planner4d_server import Planner4D
        planner = Planner4D(a.run_dir, a.mlp, epoch=a.epoch, n_samples=a.n_samples, weights=a.weights,
                            contact_mode=a.contact_mode, pin_ball=not a.no_pin_ball, pin_reach=a.pin_reach,
                            pick_consistent=a.pick_consistent)
    else:
        from g1_planner_server import G1Planner
        planner = G1Planner(a.run_dir, a.epoch, False, a.n_samples, 30, 0, 4, weights=a.weights)
    plans, plan4d, errs, times = [], [], [], []
    for i in range(len(P["seed"])):
        t0 = time.perf_counter()
        try:
            plan, info = planner.plan(P["start"][i], P["goal"][i])
            plans.append(np.asarray(plan, np.float32))
            plan4d.append(np.asarray(info.get("plan4d", np.asarray(plan)[:, [0, 1, 11, 12]]), np.float32))
            errs.append("")
        except Exception:
            plans.append(np.zeros((0, 53), np.float32))
            plan4d.append(np.zeros((0, 4), np.float32))
            errs.append(traceback.format_exc(limit=2))
        times.append(time.perf_counter() - t0)
        print(f"[full_eval] plan {i + 1}/{len(P['seed'])} {len(plans[-1])} steps {times[-1]:.1f}s"
              + (f" ERROR {errs[-1].splitlines()[-1]}" if errs[-1] else ""), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, seed=P["seed"], plan=np.array(plans, dtype=object), plan4d=np.array(plan4d, dtype=object),
             error=np.array(errs), plan_time=np.array(times),
             meta=np.array(json.dumps(dict(planner=a.planner, run_dir=a.run_dir, epoch=str(planner.epoch),
                                           mlp=a.mlp, contact_mode=a.contact_mode, weights=a.weights,
                                           pin_ball=not a.no_pin_ball, pin_reach=a.pin_reach,
                                           pick_consistent=a.pick_consistent, n_samples=a.n_samples))))
    print(f"[full_eval] {sum(1 for e in errs if not e)}/{len(errs)} plans -> {a.out}")


def cmd_reexpand(a):
    """Same 4D plans (plan4d of a plan file), new MLP: a clean A/B test of the MLP alone."""
    from g1_4d.expander import Expander
    P = np.load(a.problems)
    Z = np.load(a.plans, allow_pickle=True)
    assert np.array_equal(Z["seed"], P["seed"]), f"{a.plans} was planned for other problems"
    E = Expander(a.mlp, contact_mode=a.contact_mode)
    plans = []
    for i in range(len(P["seed"])):
        z4 = np.asarray(Z["plan4d"][i], np.float32)
        z4 = z4[:, :E.cfg.plan_dim] if len(z4) else z4      # an 8D plan (+ ball vxy) feeds a 6D MLP
        plans.append(E.expand(z4, P["start"][i]).astype(np.float32) if len(z4) else np.zeros((0, 53), np.float32))
    meta = json.loads(str(Z["meta"])) if "meta" in Z else {}
    meta.update(mlp=a.mlp, contact_mode=a.contact_mode, reexpanded_from=a.plans)
    np.savez(a.out, seed=P["seed"], plan=np.array(plans, dtype=object), plan4d=Z["plan4d"], error=Z["error"],
             plan_time=Z["plan_time"], meta=np.array(json.dumps(meta)))
    print(f"[full_eval] re-expanded {len(plans)} plans with {a.mlp} -> {a.out}")


def _sim(job):
    _oc_paths()
    from g1_4d.sim_compare import _run
    return _run(job)


def cmd_sim(a):
    from g1_4d.sim_compare import summarize
    from g1_4d.state4d import PLAN_HZ
    P = dict(np.load(a.problems))
    if a.jitter_mm > 0:                       # the simulator is deterministic on one machine: a true repeat needs this
        P["ball"] = P["ball"] + np.random.default_rng(a.jitter_seed).normal(0, a.jitter_mm / 1000, P["ball"].shape)
    jobs = []
    for i, seed in enumerate(P["seed"]):
        common = dict(BASE, ep_id=i, seed=int(seed), ball=P["ball"][i].astype(np.float64),
                      goal=P["goal_xy"][i].astype(np.float64))
        jobs.append(dict(common, key=("CFgen (scripted)", f"p{i}")))
    for spec in a.plans:
        name, path = spec.split("=", 1)
        z = np.load(path, allow_pickle=True)
        assert np.array_equal(z["seed"], P["seed"]), f"{path} was planned for other problems"
        for i, seed in enumerate(P["seed"]):
            plan = z["plan"][i]
            if len(plan) == 0:
                continue                                     # planner error: counted below
            jobs.append(dict(BASE, ep_id=i, seed=int(seed), ball=P["ball"][i].astype(np.float64),
                             goal=P["goal_xy"][i].astype(np.float64), plan=plan, dfu_mode="direct",
                             plan_hz=PLAN_HZ, key=(name, f"p{i}")))
    print(f"[full_eval] {len(jobs)} simulator runs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_sim, jobs, chunksize=1)
    arms = ["CFgen (scripted)"] + [s.split("=", 1)[0] for s in a.plans]
    table = {}
    for arm in arms:
        rows = [r for r in res if r["key"][0] == arm]
        s = summarize(rows)
        s["planner_errors"] = len(P["seed"]) - len(rows)
        table[arm] = s
        print(f"[full_eval] {arm:22s} {json.dumps(s)}", flush=True)
    json.dump(dict(args=vars(a), table=table, rows=[dict(r, key=list(r["key"])) for r in res]),
              open(a.out, "w"), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("problems")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--problems", required=True)
    p.add_argument("--planner", choices=("4d", "53d"), required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--epoch", default="latest")
    p.add_argument("--weights", default="auto", choices=["auto", "ema", "model"])
    p.add_argument("--mlp", default="")
    p.add_argument("--contact-mode", default="mlp", choices=("mlp", "plan"))
    p.add_argument("--no-pin-ball", action="store_true", help="4D: let the planned still ball drift (old behaviour)")
    p.add_argument("--pin-reach", type=float, default=0.0,
                   help="4D: also hold the still ball until the planned pelvis is within this many m of it")
    p.add_argument("--pick-consistent", action="store_true",
                   help="4D: penalise candidates whose ball leaves before the robot reaches it")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("reexpand")
    p.add_argument("--problems", default="runs/full_eval/problems.npz")
    p.add_argument("--plans", required=True)
    p.add_argument("--mlp", required=True)
    p.add_argument("--contact-mode", default="plan", choices=("mlp", "plan"))
    p.add_argument("--out", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--problems", required=True)
    p.add_argument("--plans", nargs="+", required=True, help="name=plans.npz")
    p.add_argument("--jitter-mm", type=float, default=0.0, help="random shift of every start ball (std, mm), for repeats")
    p.add_argument("--jitter-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"problems": cmd_problems, "plan": cmd_plan, "reexpand": cmd_reexpand, "sim": cmd_sim}[a.cmd](a)


if __name__ == "__main__":
    main()
