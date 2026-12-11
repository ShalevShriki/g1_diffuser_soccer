"""Run one kick with the diffusion planner and save a video, the full log and the plan.

Needs a running planner server (comp_diffuser_release/diffuser/g1_soccer/g1_planner_server.py).
Renders off-screen (MUJOCO_GL=egl), so it works over SSH without a display.

    MUJOCO_GL=egl python deploy_omnicontact/run_diffusion_kick_video.py \
        --ball 1.0 0.5 --goal 3.0 1.0 --planner-addr 127.0.0.1:5555 --out ~/g1_diffusion/videos/kick1

    # a problem from the recorded data (what the small overfit model was trained on)
    MUJOCO_GL=egl python deploy_omnicontact/run_diffusion_kick_video.py --from-dataset ~/g1_diffusion/data/g1soccer_kick_full.npz --episode 0

Writes to --out:
    kick.mp4      the episode, camera following the robot. Drawn in the scene: the diffusion
                  plan's pelvis path (blue dots), the plan's ball path (orange dots), the goal (green).
    run.log       everything the runner printed ([Diffusion] plan / fallback / replan lines ...)
    summary.json  result: touched, fell, ball travel and heading error, CFgen generator calls
                  (0 = the motion came only from the diffusion plan), plan info
    plan.npz      the plan the server returned (H x 53, 10 Hz) and the 50 Hz reference built from it
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ball", type=float, nargs=2, default=None, help="ball start x y (robot starts at the origin)")
    ap.add_argument("--goal", type=float, nargs=2, default=None, help="ball goal x y")
    ap.add_argument("--from-dataset", default="", help="take ball/goal from this recorded .npz")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--planner-addr", default="127.0.0.1:5555")
    ap.add_argument("--planner-timeout", type=float, default=120)
    ap.add_argument("--n-comp", type=int, default=None, help="stitched segments K (default: server's choice)")
    ap.add_argument("--replan", action="store_true", help="enable diffusion replanning (--dfu-replan)")
    ap.add_argument("--replan-blocking", action="store_true",
                    help="simulation waits while a replan is computed (no planning delay; headless sims run faster than real time)")
    ap.add_argument("--source", default="Diffusion", choices=["Diffusion", "CFgen"], help="CFgen = baseline video")
    ap.add_argument("--ball-rolling-friction", type=float, default=None,
                    help="ball rolling friction (0.0175 = the human data's ~1 m/s^2 slow-down; default: scene as is)")
    ap.add_argument("--extra-seconds", type=float, default=3.0, help="keep simulating after the reference ends")
    ap.add_argument("--max-seconds", type=float, default=40.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", default=str(Path.home() / "g1_diffusion" / "videos" / "kick"))
    args = ap.parse_args()

    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "run.log", "w")
    sys.stdout = Tee(sys.__stdout__, log)
    sys.stderr = Tee(sys.__stderr__, log)

    if args.from_dataset:
        d0 = np.load(os.path.expanduser(args.from_dataset))
        ball, goal = d0["ep_ball_start"][args.episode][:2], d0["ep_goal"][args.episode][:2]
    else:
        if args.ball is None or args.goal is None:
            ap.error("give --ball and --goal, or --from-dataset")
        ball, goal = np.asarray(args.ball), np.asarray(args.goal)
    print(f"[video] ball {np.round(ball, 3).tolist()} goal {np.round(goal, 3).tolist()} source {args.source}")

    import imageio.v2 as imageio
    import mujoco
    import run_skill_omnicontact as rs
    from policy.omnicontact import CFgen_kickball_cartesian as KC
    from policy.omnicontact import CFgen_meta6_kickball as K
    from policy.omnicontact import DFgen_direct as D

    calls = {"CfGenKickBall.generate": 0, "generate_cartesian": 0}

    def spy(owner, name):
        orig = getattr(owner, name)

        def f(*a, **k):
            calls[name if name == "generate_cartesian" else "CfGenKickBall.generate"] += 1
            return orig(*a, **k)
        setattr(owner, name, f)
    spy(K.CfGenKickBall, "generate")
    spy(KC, "generate_cartesian")

    argv = ["video", "--reference-source", args.source, "--task", "kickball",
            "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}", "--goal-pos", f"{goal[0]:.4f}", f"{goal[1]:.4f}",
            "--headless", "--stop-when-done", "--disable-replan"]
    if args.ball_rolling_friction is not None:
        argv += ["--ball-rolling-friction", str(args.ball_rolling_friction)]
    if args.source == "Diffusion":
        argv += ["--planner-addr", args.planner_addr, "--planner-timeout", str(args.planner_timeout)]
        if args.n_comp is not None:
            argv += ["--dfu-n-comp", str(args.n_comp)]
        if args.replan:
            argv += ["--dfu-replan"] + (["--dfu-replan-blocking"] if args.replan_blocking else [])
    sys.argv = argv
    r = rs.OmniContactRunner(rs.parse_args())
    r._prepare_episode()
    m, d, pol = r.m, r.d, r.policy

    plan = getattr(pol, "dfu_last_plan", None)
    plan = None if plan is None else np.asarray(plan)
    info = {k: v for k, v in dict(getattr(pol, "dfu_last_info", {}) or {}).items() if k != "generator"}
    used_plan = args.source == "Diffusion" and int(getattr(pol, "dfu_fallbacks", 0)) == 0 and plan is not None
    if plan is not None:
        np.savez(out / "plan.npz", plan=plan, plan_hz=10.0, ref_dof_pos=np.asarray(pol.dof_pos),
                 ref_base_pos=np.asarray(pol.ref_base_pos), ref_contact=np.asarray(pol.ref_contact),
                 ref_phase=np.asarray(pol.ref_phase))

    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), args.width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), args.height)
    renderer = mujoco.Renderer(m, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 4.5, -25.0
    ball_bid = m.body("ball").id
    gid, root = m.geom("ball_geom").id, m.body("pelvis").rootid

    def add_sphere(scene, pos, rgba, size=0.03):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                            np.asarray(pos, dtype=np.float64), np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
        scene.ngeom += 1

    markers = []
    if used_plan:
        markers += [(np.r_[p[:2], 0.02], [0.2, 0.4, 1.0, 0.8]) for p in plan[::2, 0:2]]
        markers += [(np.r_[p[:2], 0.02], [1.0, 0.6, 0.1, 0.8], ) for p in plan[::2, 11:13]]
    markers.append((np.r_[goal, 0.05], [0.1, 0.9, 0.2, 0.9]))

    writer = imageio.get_writer(out / "kick.mp4", fps=args.fps, codec="libx264", quality=7, macro_block_size=1)
    render_every = max(1, int(round(1.0 / (args.fps * m.opt.timestep))))
    start_ball = d.xpos[ball_bid].copy()
    touched, minz, done_at, tick = False, 9.0, None, 0
    n_steps = int(args.max_seconds / m.opt.timestep)
    for k in range(n_steps):
        if k % r.control_decimation == 0:
            r._run_policy_tick()
            r._handle_policy_tick_postprocess()
            tick += 1
            if done_at is None and r._should_stop_when_done():
                done_at = k
                print(f"[video] reference finished at t={k * m.opt.timestep:.2f}s")
        if done_at is not None and (k - done_at) * m.opt.timestep > args.extra_seconds:
            break
        d.ctrl[:] = r._pd_control()
        mujoco.mj_step(m, d)
        minz = min(minz, float(d.qpos[2]))
        if not touched:
            for c in d.contact[:d.ncon]:
                if gid in (c.geom1, c.geom2):
                    o = c.geom2 if c.geom1 == gid else c.geom1
                    if m.body_rootid[m.geom_bodyid[o]] == root:
                        touched = True
                        print(f"[video] robot touched the ball at t={k * m.opt.timestep:.2f}s "
                              f"(body {m.body(m.geom_bodyid[o]).name})")
                        break
        if k % render_every == 0:
            cam.lookat[:] = 0.5 * (d.qpos[:3] + d.xpos[ball_bid]) + np.array([0, 0, 0.2])
            cam.azimuth = 90.0 + np.degrees(np.arctan2(goal[1] - start_ball[1], goal[0] - start_ball[0])) - 60.0
            renderer.update_scene(d, camera=cam)
            for pos, rgba in markers:
                add_sphere(renderer.scene, pos, rgba)
            writer.append_data(renderer.render())
    writer.close()

    end_ball = d.xpos[ball_bid].copy()
    disp, gdir = end_ball[:2] - start_ball[:2], goal - start_ball[:2]
    heading = None
    if np.linalg.norm(disp) > 0.05:
        a = np.arctan2(disp[1], disp[0]) - np.arctan2(gdir[1], gdir[0])
        heading = float(np.degrees((a + np.pi) % (2 * np.pi) - np.pi))
    summary = dict(
        source=args.source, ball=np.round(ball, 3).tolist(), goal=np.round(goal, 3).tolist(),
        diffusion_plan_used=bool(used_plan), fallbacks_to_cfgen=int(getattr(pol, "dfu_fallbacks", 0)),
        cfgen_generator_calls=calls, plan_shape=None if plan is None else list(plan.shape), plan_info=info,
        touched=touched, fell=minz < 0.45, ball_travel_m=float(np.linalg.norm(disp)),
        heading_err_deg=heading, ball_end=np.round(end_ball, 3).tolist(),
        video=str(out / "kick.mp4"),
    )
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print("[video] summary:", json.dumps(summary, default=str))
    print(f"[video] saved {out / 'kick.mp4'}, {out / 'run.log'}, {out / 'summary.json'}")


if __name__ == "__main__":
    main()
