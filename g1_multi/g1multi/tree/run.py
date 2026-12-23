"""Batch runner of the three-player trial (trial.py): two attackers + a goalkeeper, tree planner or the fixed rule.

    # planner server first (compdfu_ogb_release env, GPU), as for the relay: wait for "ready on 5603"
    (cd ../g1_4d_mlp && conda activate compdfu_ogb_release && PYTHONDONTWRITEBYTECODE=1 python -u g1_4d/ms_server.py \
       --run-dir ../g1_multi/runs/models/o14d_v4_80k --epoch 40000 --mlp runs/mlp6d_taps_aug8/mlp.npz --port 5603)
    conda activate omnicontact; export MUJOCO_GL=egl
    python -m g1multi.tree.run --planner tree --keeper box --n 24 --workers 8 --out runs/tree/tree_box
    python -m g1multi.tree.run --planner rule --keeper box --n 24 --workers 8 --out runs/tree/rule_box
    python -m g1multi.tree.run --planner chain --keeper box --n 24 --workers 8 --out runs/tree/chain_box
    python -m g1multi.tree.render runs/tree/tree_box/run_003.npz          # video of one run

--keeper box (default): kinematic capsule; g1: a third G1 (scripted CFgen side steps); none: empty goal.
--n-attackers 1: attacker 1 alone against the keeper (no pass actions).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

from g1multi import paths

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build(seed, keeper, n_attackers, port, goal_width=1.8, goal_height=1.2):
    """World, attackers, keeper and the tree's model for one seed (also used by render.py with port=None)."""
    from g1multi.config import RobotSpec, make_team
    from dataclasses import replace
    from g1multi.tree.keeper import G1_KEEPER, KeeperCfg, goal_resize_hook, keeper_world_hook
    from g1multi.tree.model import Field, Model, Outcomes
    from g1multi.tree.trial import make_layout
    from g1multi.world import MultiWorld
    L = make_layout(seed, n_attackers)
    goal = tuple(L["goal"])
    kcfg = {"box": KeeperCfg(), "g1": G1_KEEPER, "none": None}[keeper]
    half_w = goal_width / 2
    if kcfg is not None:
        kcfg = replace(kcfg, max_s=half_w - 0.05)
    over = {}
    n_robots = n_attackers
    if n_attackers >= 2:
        over[1] = dict(home_xy=tuple(L["robot2"][:2]), home_yaw=float(L["robot2"][2]), team=0)
    if keeper == "g1":
        from g1multi.tree.keeper import GoalFrame
        gf = GoalFrame(goal)
        kp = gf.world(np.array([-kcfg.line_off, 0.0]))
        over[n_robots] = dict(home_xy=(float(kp[0]), float(kp[1])), home_yaw=float(gf.yaw + np.pi), team=1)
        n_robots += 1
    specs = make_team(RobotSpec(home_xy=tuple(L["robot1"][:2]), home_yaw=float(L["robot1"][2])), n_robots, overrides=over)
    hooks = [goal_resize_hook(goal_width, goal_height)] + ([keeper_world_hook(goal, kcfg)] if keeper == "box" else [])
    world = MultiWorld(specs, goals=[goal], spec_hook=lambda spec: [h(spec) for h in hooks])
    model = Model(Field(goal, keeper=kcfg, half_w=half_w), Outcomes(os.path.join(HERE, "runs/tree/outcomes.json")))
    return L, specs, world, model, kcfg


def run_job(job):
    paths.setup()
    from g1multi.multistage import MultiStageAgent
    from g1multi.tree.keeper import KeeperBox, KeeperG1
    from g1multi.tree.trial import TreeTrial
    L, specs, world, model, kcfg = build(job["seed"], job["keeper"], job["n_attackers"], job["port"],
                                         job["goal_width"], job["goal_height"])
    agents = [MultiStageAgent(s, world, job["port"], seed=job["seed"] + 1000 * k) for k, s in enumerate(specs)]
    for k, a in enumerate(agents):
        a.label = f"Attacker {k + 1}" if k < job["n_attackers"] else "Keeper"
    dt = float(agents[0].runner.simulation_dt)
    decim = int(agents[0].runner.control_decimation)
    world.m.opt.timestep = dt
    for a in agents:
        a.place_home()
    world.place_ball(L["ball"])
    world.forward()
    for a in agents:
        a.start()
    atk = agents[:job["n_attackers"]]
    for a in atk[1:]:
        a.wait(at_once=True)
    if job["keeper"] == "box":
        keeper = KeeperBox(world, L["goal"], kcfg, dt=dt * decim)
        kgeom = world.m.geom("keeper_geom").id
    elif job["keeper"] == "g1":
        keeper, kgeom = KeeperG1(agents[-1], L["goal"], kcfg), None
    else:
        keeper, kgeom = None, None
    tr = TreeTrial(atk, keeper, world, L, model, planner=job["planner"], depth=job["depth"], width=job["width"],
                   particles=job["particles"], max_calls=job["max_calls"], seed=job["seed"])
    qpos, kxy, info, tick = [], [], [], 0
    for k in range(int(job["seconds"] / dt)):
        if k % decim == 0:
            if keeper is not None and not tr.done:
                keeper.update()
            tr.tick(tick)
            if tr.done and tick - tr.end_tick > 75:          # 1.5 s more, then stop
                break
            for a in agents:
                a.policy_tick()
            if tick % 2 == 0:                                 # 25 frames per second for the video
                qpos.append(world.d.qpos.copy().astype(np.float32))
                kxy.append(keeper.xy if keeper is not None else np.zeros(2))
                info.append([tr.active, atk[tr.active].act, float(tr.result == "GOAL"), float(tr.result == "SAVED"), float(tr.done)])
            tick += 1
        for a in agents:
            a.apply_pd()
        world.step()
        if not tr.saved and not tr.done:                      # the ball touched the keeper: a save
            if kgeom is not None:
                for c in world.d.contact[:world.d.ncon]:
                    if {int(c.geom1), int(c.geom2)} == {world.ball_geom, kgeom}:
                        tr.saved = True
                        break
            elif job["keeper"] == "g1" and world.last_touch == agents[-1].name:
                tr.saved = True
    tr.finish(tick, "time is up")
    res = dict(seed=job["seed"], planner=job["planner"], keeper=job["keeper"], n_attackers=job["n_attackers"],
               seconds=round(tick / 50, 1), fell=[a.label for a in agents if a.fell], **tr.summary())
    np.savez_compressed(job["out"], qpos=np.array(qpos), keeper_xy=np.array(kxy, np.float32), info=np.array(info, np.float32),
                        result=json.dumps(res), events=json.dumps(tr.events, default=float),
                        decisions=json.dumps(tr.decisions, default=float), seed=job["seed"],
                        job=json.dumps(dict(job, ball_qpos=int(world.ball_qpos))))
    return res


def _safe(job):
    try:
        return run_job(job)
    except Exception:
        return dict(seed=job["seed"], result="ERROR", goal=False, saved=False, passed=False, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planner", default="tree", choices=("tree", "rule", "chain"))
    ap.add_argument("--keeper", default="box", choices=("box", "g1", "none"))
    ap.add_argument("--n-attackers", type=int, default=2, choices=(1, 2))
    ap.add_argument("--n", type=int, default=12, help="seeds first-seed .. first-seed + n - 1 (seed 0: the exact layout)")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--port", type=int, default=5603, help="ms_server.py")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--particles", type=int, default=32)
    ap.add_argument("--max-calls", type=int, default=16, help="planner calls of both attackers together")
    ap.add_argument("--seconds", type=float, default=200.0)
    ap.add_argument("--goal-width", type=float, default=1.8, help="goal mouth (m); the scene's own goal is 0.9 m (runs before v4)")
    ap.add_argument("--goal-height", type=float, default=1.2, help="m; scene's own: 0.75")
    ap.add_argument("--out", default="runs/tree/trial")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    jobs = [dict(seed=s, port=a.port, planner=a.planner, keeper=a.keeper, n_attackers=a.n_attackers, depth=a.depth,
                 width=a.width, particles=a.particles, max_calls=a.max_calls, seconds=a.seconds,
                 goal_width=a.goal_width, goal_height=a.goal_height,
                 out=os.path.join(out, f"run_{s:03d}.npz")) for s in range(a.first_seed, a.first_seed + a.n)]
    t0 = time.time()
    if a.workers <= 1:
        res = [_safe(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            res = list(pool.imap(_safe, jobs))
    for r in res:
        print("[tree] " + json.dumps(r, default=str), flush=True)
    c = lambda k: sum(bool(r.get(k)) for r in res)  # noqa: E731
    print(f"[tree] {len(res)} runs ({a.planner}, keeper {a.keeper}): GOAL {c('goal')}, saved {c('saved')}, "
          f"passes {c('passed')}, falls {c('fell')}, errors {sum('error' in r for r in res)} | {time.time() - t0:.0f} s", flush=True)
    json.dump(dict(args=vars(a), runs=res), open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
