"""Walking episodes (no kick): walk to a pose and stop, or walk to the ball and stop in kick stance.

For a future multi-skill planner ("walk to the ball", "walk to (x, y)", then "kick" / "dribble"): our kick
data always walks AND kicks, so a planner never sees walking that ends in a stop, or a stop next to the ball
without a kick. Each episode chains 1-3 legs; each leg is one of
    goto     walk to a random pose 0.5-3.5 m away (random final heading), avoiding the ball
    to_ball  walk to the right-foot kick stance behind the ball for a random kick direction
             (CFgen stance: 0.28 m behind, 0.08 m to the left of the ball), facing that direction
then stands still 0.5-2.5 s. The reference is built from CFgen's own walking blocks (turn, walk, turn,
obstacle waypoints around the ball); CF-Track tracks it in MuJoCo; the ball is plain physics.

Saved like the kick / dribble data (53D reference states + real ball), plus per step: `phase` (CFgen phase),
`skill` (skill_labels: stand / walk), `leg` (leg index), `cmd` (the leg's target x, y, yaw) and `leg_mode`
(0 goto, 1 to_ball). Per episode: reached (every leg ended within 0.25 m / 25 deg of its target, measured on
the REAL robot), fell, touched (bumped the ball), good = reached and not fell and not touched.

    python g1_4d/gen_walk.py --n 8 --workers 8 --video 2 --out runs/walk_dev/dev.npz
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
DEPLOY = os.path.join(OC, "deploy_omnicontact")
sys.path.insert(0, ROOT)
sys.path.insert(0, DEPLOY)
sys.path.insert(0, OC)
os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")
CONTROL_HZ = 50.0
STANCE_BACK, STANCE_LEFT = 0.28, 0.08      # CFgen kick stance relative to the ball (right foot)
REACH_M, REACH_DEG = 0.25, 25.0


def _yaw_of_quat(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def build_leg(gen, *, pelvis_pos, pelvis_quat, target_xy, target_yaw, obj_pos, obj_quat, box_half_dims, stand_frames):
    """One leg: CFgen approach (turn, walk, turn; waypoints around the ball), then stand still."""
    from common.utils import yaw_quat, yaw_to_quat
    from policy.omnicontact.CFgen_kickball_cartesian import DEFAULT_PELVIS_Z
    b = gen._new_builder()
    gen._append_loco_approach_with_waypoints(
        b, phase_turn_to_walk=11, phase_walk=11, phase_turn_to_target=11,
        pelvis_start=np.asarray(pelvis_pos, np.float32).reshape(3),
        pelvis_target=np.r_[np.asarray(target_xy, np.float32)[:2], DEFAULT_PELVIS_Z].astype(np.float32),
        yaw_start=yaw_quat(pelvis_quat), yaw_target=yaw_to_quat(float(target_yaw)).astype(np.float32),
        step_linear=gen.step_linear, step_angular=gen.step_angular,
        object_pos=np.asarray(obj_pos, np.float32).reshape(3), object_quat=obj_quat, obstacle_half_dims=box_half_dims)
    b.pad(12, contact=gen._contact0, count=int(stand_frames))
    return b.finalize()


def sample_leg(rng, pelvis_xy, ball_xy, p_to_ball):
    if rng.random() < p_to_ball:
        a = rng.uniform(-np.pi, np.pi)                       # kick direction
        u = np.array([np.cos(a), np.sin(a)])
        n = np.array([-u[1], u[0]])
        return 1, ball_xy - STANCE_BACK * u + STANCE_LEFT * n, a
    for _ in range(50):                                      # goto: keep the target off the ball
        r, th = rng.uniform(0.5, 3.5), rng.uniform(-np.pi, np.pi)
        t = pelvis_xy + r * np.array([np.cos(th), np.sin(th)])
        if np.linalg.norm(t - ball_xy) > 0.6 and np.linalg.norm(t) < 5.0:
            break
    return 0, t, rng.uniform(-np.pi, np.pi)


def run_job(job: dict) -> dict:
    os.chdir(OC)
    import mujoco
    import run_skill_omnicontact as rs
    from policy.omnicontact import CFgen_meta6_kickball as kickmod
    from policy.omnicontact import dfu_state
    from policy.omnicontact.CFgen_meta6_kickball import CfGenKickBall
    from policy.omnicontact.CFgen_reference import commit_cfgen_reference

    from g1_4d.skill_labels import from_phases

    rng = np.random.default_rng(job["seed"])
    r0, th = rng.uniform(0.8, 3.0), rng.uniform(-np.pi, np.pi)
    ball = np.array([r0 * np.cos(th), r0 * np.sin(th)])
    n_legs = int(rng.integers(job.get("legs", (1, 3))[0], job.get("legs", (1, 3))[1] + 1))
    p_to_ball = float(job.get("p_to_ball", 0.4))
    legs = []                                                # (mode, target_xy, target_yaw, stand_frames)

    def next_leg(pelvis_xy, ball_xy):
        mode, txy, tyaw = sample_leg(rng, np.asarray(pelvis_xy)[:2], np.asarray(ball_xy)[:2], p_to_ball)
        legs.append(dict(mode=mode, xy=np.asarray(txy, np.float64), yaw=float(tyaw),
                         stand=int(rng.integers(25, 126))))
        return legs[-1]

    orig_generate = kickmod.CfGenKickBall.generate

    def first_generate(self, pelvis_pos, pelvis_quat, obj_pos, obj_quat, box_half_dims=np.array([.15, .15, .15]),
                       target_obj_pos=None, task="kickball"):
        lg = next_leg(np.asarray(pelvis_pos).reshape(3)[:2], np.asarray(obj_pos).reshape(3)[:2])
        traj = build_leg(self, pelvis_pos=pelvis_pos, pelvis_quat=pelvis_quat, target_xy=lg["xy"], target_yaw=lg["yaw"],
                         obj_pos=obj_pos, obj_quat=obj_quat, box_half_dims=box_half_dims, stand_frames=lg["stand"])
        return traj, lg["yaw"]

    kickmod.CfGenKickBall.generate = first_generate
    far = ball + np.array([30.0, 0.0])                        # the runner wants a goal; walking ignores it
    argv = ["walk", "--reference-source", "CFgen", "--task", "kickball",
            "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}", "--goal-pos", f"{far[0]:.4f}", f"{far[1]:.4f}",
            "--headless", "--disable-replan", "--seed", str(job["seed"] % (2**31)),
            "--ball-rolling-friction", str(job.get("rolling_friction", 0.0175))]
    old = sys.argv
    sys.argv = argv
    try:
        r = rs.OmniContactRunner(rs.parse_args())
        r._prepare_episode()
    finally:
        sys.argv = old
        kickmod.CfGenKickBall.generate = orig_generate
    m, d, pol = r.m, r.d, r.policy
    bid = m.body("ball").id
    gid = m.geom("ball_geom").id
    root = m.body("pelvis").rootid
    vadr = m.jnt_dofadr[m.body_jntadr[bid]]

    ren = frames = None
    if job.get("video"):
        m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
        for g in range(m.ngeom):
            if (m.geom(g).name or "").startswith("ref_"):
                m.geom_rgba[g, 3] = 0.0
        ren = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.elevation, cam.azimuth = 4.5, -30.0, 90.0
        frames = []
    every = max(1, int(round(1.0 / (25.0 * m.opt.timestep))))

    keys = ("ref_base_pos", "ref_base_quat", "ref_left_ankle_future_pos", "ref_right_ankle_future_pos",
            "ref_contact", "dof_pos", "ref_phase")
    segs, cur = [], dict(frame_idx=[], ball_p=[], ball_v=[], pelvis=[])
    results, touched, fell = [], False, False
    max_steps = int((14.0 * n_legs + 4.0) / m.opt.timestep)
    tick, end_tick = 0, None

    def close_segment():
        if cur["frame_idx"]:
            segs.append(dict(traj={k: np.asarray(getattr(pol, k)).copy() for k in keys},
                             leg=min(len(segs), len(legs) - 1),          # frames after the last leg: still its stand
                             **{k: list(v) for k, v in cur.items()}))
        for v in cur.values():
            v.clear()

    for k in range(max_steps):
        if k % r.control_decimation == 0:
            n_ref = len(pol.ref_left_wrist_pos)
            if end_tick is None and pol.counter_step >= n_ref - 2:          # this leg is done
                lg = legs[len(results)]
                yaw = _yaw_of_quat(d.qpos[3:7])
                derr = float(np.linalg.norm(d.qpos[:2] - lg["xy"]))
                yerr = float(np.degrees(abs(np.angle(np.exp(1j * (yaw - lg["yaw"]))))))
                results.append(dict(mode=lg["mode"], dist_err=round(derr, 3), yaw_err=round(yerr, 1),
                                    reached=bool(derr <= REACH_M and yerr <= REACH_DEG)))
                close_segment()
                if len(results) >= n_legs:
                    end_tick = tick
                else:
                    r._sync_state_cmd_from_mj()
                    fk = pol._get_fk_info()
                    gen = CfGenKickBall(pad=5)
                    pol.traj_generator = gen
                    lg = next_leg(fk["pelvis"]["pos"][:2], pol.state_cmd.obj_pos[:2])
                    traj = build_leg(gen, pelvis_pos=fk["pelvis"]["pos"], pelvis_quat=fk["pelvis"]["quat"],
                                     target_xy=lg["xy"], target_yaw=lg["yaw"], obj_pos=pol.state_cmd.obj_pos.copy(),
                                     obj_quat=pol.state_cmd.obj_quat.copy(), box_half_dims=pol.box_dims,
                                     stand_frames=lg["stand"])
                    commit_cfgen_reference(pol, traj, lg["yaw"], pol.goal_pos.copy())
                    pol.counter_step = 0
                    pol.success, pol.switch_to_loco = "", False
                    pol.policy_output.success, pol.policy_output.switch_to_loco = "", False
            if end_tick is not None and tick - end_tick > 10:
                break
            cur["frame_idx"].append(min(int(pol.counter_step), len(pol.ref_left_wrist_pos) - 1))
            cur["ball_p"].append(d.xpos[bid].copy())
            cur["ball_v"].append(d.qvel[vadr:vadr + 3].copy())
            cur["pelvis"].append(d.qpos[:3].copy())
            if end_tick is None:
                r._run_policy_tick()
            tick += 1
        d.ctrl[:] = r._pd_control()
        mujoco.mj_step(m, d)
        if d.qpos[2] < 0.45:
            fell = True
            break
        if not touched:
            for c in d.contact[:d.ncon]:
                if gid in (c.geom1, c.geom2):
                    o = c.geom2 if c.geom1 == gid else c.geom1
                    if m.body_rootid[m.geom_bodyid[o]] == root:
                        touched = True
                        break
        if frames is not None and k % every == 0:
            cam.lookat[:] = 0.5 * (d.qpos[:3] + d.xpos[bid]) + np.array([0, 0, 0.1])
            ren.update_scene(d, camera=cam)
            frames.append(ren.render().copy())
    close_segment()

    states, pel, phases, leg_i = [], [], [], []
    for s in segs:
        fi = np.asarray(s["frame_idx"])
        states.append(dfu_state.full_states_from_reference(s["traj"], fi, np.asarray(s["ball_p"]), np.asarray(s["ball_v"])))
        pel.append(np.asarray(s["pelvis"], np.float32))
        phases.append(np.asarray(s["traj"]["ref_phase"]).reshape(-1)[fi].astype(np.int16))
        leg_i.append(np.full(len(fi), s["leg"], np.int8))
    states = np.concatenate(states).astype(np.float32)
    phases = np.concatenate(phases)
    leg_i = np.concatenate(leg_i)
    cmd = np.array([[legs[i]["xy"][0], legs[i]["xy"][1], legs[i]["yaw"]] for i in leg_i], np.float32)
    mode = np.array([legs[i]["mode"] for i in leg_i], np.int8)
    reached = len(results) == n_legs and all(x["reached"] for x in results)
    out = dict(ep_id=job["ep_id"], seed=job["seed"], states=states, pelvis_sim=np.concatenate(pel), ball_start=ball,
               phase=phases, skill=from_phases(states, phases, swing_phases=()), leg=leg_i, cmd=cmd, leg_mode=mode,
               legs=results, n_legs=n_legs, fell=fell, touched=touched, reached=bool(reached),
               good=bool(reached and not fell and not touched))
    if frames is not None:
        out["frames"] = frames
    return out


def _safe(job):
    try:
        return run_job(job)
    except Exception:
        return dict(ep_id=job["ep_id"], error=traceback.format_exc())


def save(results, path):
    ok = [r for r in results if "error" not in r]
    L = np.array([len(r["states"]) for r in ok], np.int64)
    term = np.zeros(int(L.sum()), bool)
    term[np.cumsum(L) - 1] = True
    cat = lambda k: np.concatenate([r[k] for r in ok])  # noqa: E731
    np.savez_compressed(
        path, observations=cat("states"), terminals=term, ep_length=L, phase=cat("phase"), skill=cat("skill"),
        leg=cat("leg"), cmd=cat("cmd"), leg_mode=cat("leg_mode"),
        ep_source=np.array(["walk"] * len(ok)), ep_variant=np.array(["walk"] * len(ok)),
        ep_ball_start=np.stack([r["ball_start"] for r in ok]), ep_n_legs=np.array([r["n_legs"] for r in ok]),
        ep_good=np.array([r["good"] for r in ok]), ep_reached=np.array([r["reached"] for r in ok]),
        ep_fell=np.array([r["fell"] for r in ok]), ep_touched=np.array([r["touched"] for r in ok]),
        ep_legs=np.array([json.dumps(r["legs"]) for r in ok]), ep_seed=np.array([r["seed"] for r in ok]),
        control_hz=np.array(CONTROL_HZ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--legs", type=int, nargs=2, default=(1, 3))
    ap.add_argument("--p-to-ball", type=float, default=0.4, help="share of legs that end in kick stance at the ball")
    ap.add_argument("--video", type=int, default=0)
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("I", "N"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jobs = [dict(ep_id=i, seed=a.seed * 1000003 + i, legs=tuple(a.legs), p_to_ball=a.p_to_ball, video=i < a.video)
            for i in range(a.n)]
    if a.shard:
        jobs = jobs[a.shard[0]::a.shard[1]]
    t0 = time.time()
    from g1_4d.pool_batches import run_batched          # crash-safe, resumable (see pool_batches.py)
    res = run_batched(_safe, jobs, out + ".parts", a.workers)
    for r in res:
        if "error" in r:
            print(f"[walk] ep {r['ep_id']} ERROR\n{r['error']}")
            continue
        print(f"[walk] ep {r['ep_id']:3d} good={r['good']!s:5s} legs {r['legs']} fell={r['fell']} touched={r['touched']}",
              flush=True)
        if "frames" in r:
            import imageio.v2 as imageio
            from g1_4d.render_gen_kick import caption
            txt = (f"walk {'GOOD' if r['good'] else 'bad'}: " +
                   ", ".join(f"{'to ball' if x['mode'] else 'goto'} {x['dist_err']:.2f} m" for x in r["legs"]))
            imageio.mimsave(os.path.splitext(out)[0] + f"_ep{r['ep_id']:03d}.mp4",
                            [caption(f, txt) for f in r.pop("frames")], fps=25, macro_block_size=1)
    ok = [r for r in res if "error" not in r]
    if ok:
        save(res, out)
    print(f"[walk] {sum(r['good'] for r in ok)}/{len(ok)} good, {len(res) - len(ok)} errors, "
          f"{time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
