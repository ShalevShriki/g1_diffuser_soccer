"""Does a robot in the shared world behave exactly like the original single-robot run?

A  original OmniContactRunner, its own loop (as record_kick_dataset.run_episode), CFgen kick
B  an identical runner wrapped in a RobotAgent inside a 1-robot MultiWorld, with a world frame
   shift (--shift x y yaw): the robot and ball are placed at the shifted pose in the world, and the agent
   maps back to the runner's local frame. With shift 0 0 0 the trajectories must match exactly.
C  the game path: a fresh agent, start() + kick(goal) from the same robot/ball/goal (no reset by the runner)

    python tests/test_equivalence.py --ticks 500 --shift 0 0 0
    python tests/test_equivalence.py --ticks 500 --shift 3 -1 0.7
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1multi import paths  # noqa: E402

paths.setup()
import mujoco  # noqa: E402


def make_runner(ball, goal, seed, reset=True):
    old, cwd = sys.argv, os.getcwd()
    os.chdir(paths.OC)
    import run_skill_omnicontact as rs
    sys.argv = ["t", "--reference-source", "CFgen", "--task", "kickball", "--init-pos", str(ball[0]), str(ball[1]),
                "--goal-pos", str(goal[0]), str(goal[1]), "--headless", "--stop-when-done", "--disable-replan",
                "--seed", str(seed), "--ball-rolling-friction", "0.0175"] + ([] if reset else ["--no-reset-env"])
    try:
        return rs.OmniContactRunner(rs.parse_args())
    finally:
        sys.argv, _ = old, os.chdir(cwd)


def run_original(ball, goal, seed, ticks, perturb=0.0):
    np.random.seed(seed)
    r = make_runner(ball, goal, seed)
    r._prepare_episode()
    r.d.qpos[0] += perturb                   # chaos baseline: how fast do tiny differences grow?
    mujoco.mj_forward(r.m, r.d)              # start both A and B from fresh body poses
    bid = r.m.body("ball").id
    pel, bal = [], []
    for k in range(ticks * r.control_decimation):
        if k % r.control_decimation == 0:
            bq = int(r.m.jnt_qposadr[r.m.joint("ball").id])
            pel.append(r.d.qpos[:3].copy()); bal.append(r.d.qpos[bq:bq + 3].copy())
            r._run_policy_tick()
        r.d.ctrl[:] = r._pd_control()
        mujoco.mj_step(r.m, r.d)
    return np.array(pel), np.array(bal)


def run_wrapped(ball, goal, seed, ticks, shift, game_path=False):
    from g1multi.agent import Frame, RobotAgent
    from g1multi.config import RobotSpec
    from g1multi.world import MultiWorld
    np.random.seed(seed)
    spec = RobotSpec()
    F = Frame(*shift)
    if not game_path:
        r = make_runner(ball, goal, seed)
        r._prepare_episode()                 # same reset + reference as the original
    else:
        r = make_runner(ball, goal, seed, reset=False)
    world = MultiWorld([spec], rolling_friction=0.0175)
    world.m.opt.timestep = r.simulation_dt
    ag = RobotAgent(spec, world, runner=r)
    ag.frame = F
    # world state = the runner's current state moved by the shift
    q, v = F.free_to_world(r.d.qpos[ag.p_root_q:ag.p_root_q + 7], r.d.qvel[ag.p_root_v:ag.p_root_v + 6])
    world.d.qpos[ag.w_root_q:ag.w_root_q + 7], world.d.qvel[ag.w_root_v:ag.w_root_v + 6] = q, v
    world.d.qpos[ag.w_jq], world.d.qvel[ag.w_jv] = r.d.qpos[ag.p_jq], r.d.qvel[ag.p_jv]
    if game_path:
        world.place_ball(F.to_world_xy(ball))
    else:
        q, v = F.free_to_world(r.d.qpos[ag.p_ball_q:ag.p_ball_q + 7], r.d.qvel[ag.p_ball_v:ag.p_ball_v + 6])
        world.d.qpos[world.ball_qpos:world.ball_qpos + 7], world.d.qvel[world.ball_dof:world.ball_dof + 6] = q, v
    same = not game_path and world.m.nq == r.m.nq and world.m.nv == r.m.nv
    if same:                                 # same layout: copy the rest of the start state (solver warmstart,
        for f in ("act", "qacc_warmstart", "ctrl"):          # controls; robot/ball poses moved by the shift)
            getattr(world.d, f)[:] = getattr(r.d, f)
        if not any(shift):
            for f in ("qpos", "qvel", "mocap_pos", "mocap_quat"):
                getattr(world.d, f)[:] = getattr(r.d, f)
        world.d.time = r.d.time
    world.forward()
    if game_path:
        ag.start()
        ag.kick(F.to_world_xy(goal))
    pel, bal = [], []
    for k in range(ticks * r.control_decimation):
        if k % r.control_decimation == 0:
            p = world.d.qpos[ag.w_root_q:ag.w_root_q + 3].copy()
            b = world.d.qpos[world.ball_qpos:world.ball_qpos + 3].copy()
            p[:2], b[:2] = F.to_local_xy(p), F.to_local_xy(b)
            pel.append(p); bal.append(b)
            ag.policy_tick()
        ag.apply_pd()
        world.step()
    return np.array(pel), np.array(bal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=500)
    ap.add_argument("--shift", type=float, nargs=3, default=[0, 0, 0])
    ap.add_argument("--ball", type=float, nargs=2, default=[1.5, 0.4])
    ap.add_argument("--goal", type=float, nargs=2, default=[4.5, 1.0])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--chaos", action="store_true", help="also run A with a 1e-9 m perturbation")
    ap.add_argument("--game-path", action="store_true", help="also run C (start + kick, as in a game)")
    a = ap.parse_args()
    pa, ba = run_original(a.ball, a.goal, a.seed, a.ticks)
    pb, bb = run_wrapped(a.ball, a.goal, a.seed, a.ticks, a.shift)
    if a.chaos:
        pp, bp = run_original(a.ball, a.goal, a.seed, a.ticks, perturb=1e-9)
        d = np.abs(pa - pp).max(1)
        print(f"chaos baseline (A with pelvis x + 1e-9 m): max pelvis diff {d.max():.2e} m, ball moved "
              f"{np.linalg.norm(bp[-1, :2] - bp[0, :2]):.2f} m; first tick > 1 mm: "
              f"{int(np.argmax(d > 1e-3)) if (d > 1e-3).any() else 'none'}")
    dp = np.abs(pa - pb).max(1)
    db = np.abs(ba - bb).max(1)
    print(f"A vs B (shift {a.shift}): max pelvis diff {dp.max():.2e} m, max ball diff {db.max():.2e} m; "
          f"first tick with pelvis diff > 1 mm: {int(np.argmax(dp > 1e-3)) if (dp > 1e-3).any() else 'none'}")
    for name, p, b in (("A original", pa, ba), ("B wrapped", pb, bb)):
        print(f"  {name}: ball moved {np.linalg.norm(b[-1, :2] - b[0, :2]):.2f} m, "
              f"max ball speed {np.linalg.norm(np.diff(b[:, :2], axis=0), axis=1).max() * 50:.2f} m/s, "
              f"pelvis min z {p[:, 2].min():.2f}")
    if a.game_path:
        pc, bc = run_wrapped(a.ball, a.goal, a.seed, a.ticks, a.shift, game_path=True)
        print(f"  C game path: ball moved {np.linalg.norm(bc[-1, :2] - bc[0, :2]):.2f} m, "
              f"max ball speed {np.linalg.norm(np.diff(bc[:, :2], axis=0), axis=1).max() * 50:.2f} m/s, "
              f"pelvis min z {pc[:, 2].min():.2f}")


if __name__ == "__main__":
    main()
