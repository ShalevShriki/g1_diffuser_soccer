"""Dribble, then kick, in one simulated episode: the data that shows the planner WHEN to change action.

The robot pushes the ball toward a goal with small taps (gen_dribble.py) and applies one rule after every tap:
    ball (where it will stop) farther than --thr metres from the goal  -> another tap
    within --thr                                                       -> kick at the goal
The kick is a recorded human kick (kick_library.py) that best fits the robot-ball-goal geometry at that moment; if the
robot is > 0.15 m or > 25 deg from the clip's entry pose it first walks there. CF-Track tracks everything in MuJoCo.

good = no fall, every tap touched the ball, the last action is a strict kick (kick_outcome.py) within 45 deg of the goal.

    python g1_4d/gen_dribble_kick.py --n 8 --workers 8 --video 8 --thr 3 --out runs/dribble_kick_dev/dev.npz

Saved per step: observations (53D, as the kick data), phase, skill (stand / walk / tap / kick), piece (0 dribble,
1 walk to the kick, 2 kick, 3 back to a stand); per episode: ep_goal, ep_switch_thr, ep_switch_dist, ep_switch_tick, ep_outcome, ...
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
sys.path.insert(0, ROOT)
from g1_4d.gen_dribble import BALL_DECEL, CONTROL_HZ, FIXED, TAP_RANGES, _plan_tap, generate_tap  # noqa: E402
from g1_4d.kick_library import STATS, KickLibrary, blend_in  # noqa: E402


ANKLES = ("left_ankle_pitch_link", "right_ankle_pitch_link")


def rest_point(ball_xy, ball_v):
    """Where a rolling ball will stop."""
    v = np.asarray(ball_v, np.float64)[:2]
    sp = float(np.linalg.norm(v))
    return np.asarray(ball_xy, np.float64)[:2] + (v / sp * sp * sp / (2 * BALL_DECEL) if sp > 0.05 else 0.0)


def _commit(pol, traj, yaw):
    from policy.omnicontact.CFgen_reference import commit_cfgen_reference
    commit_cfgen_reference(pol, traj, yaw, pol.goal_pos.copy())
    pol.counter_step = 0
    pol.success, pol.switch_to_loco = "", False
    pol.policy_output.success, pol.policy_output.switch_to_loco = "", False


def start_stand(pol):
    """After the kick: a short step to a normal stand. The clips end in a leaning mid-step pose; holding that pose caused
    99% of the falls after a kick (PROGRESS.md 2026-12-12)."""
    from policy.omnicontact.CFgen_meta6_kickball import CfGenKickBall

    from g1_4d.gen_walk import build_leg
    fk = pol._get_fk_info()
    p = np.asarray(fk["pelvis"]["pos"], np.float64).reshape(3)
    w, x, y, z = np.asarray(fk["pelvis"]["quat"], np.float64).reshape(4)
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    feet = np.mean([np.asarray(fk[k]["pos"], np.float64).reshape(3)[:2] for k in ANKLES], axis=0)
    gen = CfGenKickBall(pad=5)
    pol.traj_generator = gen
    obj = np.asarray(pol.state_cmd.obj_pos, np.float32).reshape(3)
    traj = build_leg(gen, pelvis_pos=p, pelvis_quat=fk["pelvis"]["quat"], target_xy=feet, target_yaw=yaw, obj_pos=obj,
                     obj_quat=pol.state_cmd.obj_quat.copy(), box_half_dims=pol.box_dims, stand_frames=15)
    _commit(pol, traj, yaw)
    return "stand"


def start_kick(pol, lib, ball_xy, goal_xy, rng, info, walk_ok):
    """Commit the kick (returns "kick"), or a walk to the clip's entry pose first (returns "walk")."""
    from policy.omnicontact.CFgen_meta6_kickball import CfGenKickBall
    from policy.omnicontact.DFgen_direct import plan_to_reference

    from g1_4d.gen_walk import build_leg
    fk = pol._get_fk_info()
    p = np.asarray(fk["pelvis"]["pos"], np.float64).reshape(3)
    w, x, y, z = np.asarray(fk["pelvis"]["quat"], np.float64).reshape(4)
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    if walk_ok:
        s, _, dp, dy, clip = lib.pick(p[:2], yaw, ball_xy, goal_xy, rng, top=info.get("_top", 8))
        info["_walk_to"] = (s, clip, np.asarray(ball_xy, np.float64))
    else:                                                # the clip we walked to, moved with the ball if it rolled
        s, clip, b0 = info["_walk_to"]
        s = s.copy()
        for a, b in ((0, 1), (5, 6), (8, 9), (11, 12)):
            s[:, [a, b]] += ball_xy - b0
        dp = float(np.linalg.norm(s[0, :2] - p[:2]))
    obj = np.r_[ball_xy, pol.state_cmd.obj_pos[2]].astype(np.float32)
    if walk_ok and (dp > 0.15 or dy > np.radians(25)):
        info["walked"] = True
        gen = CfGenKickBall(pad=5)
        pol.traj_generator = gen
        ty = float(np.arctan2(s[0, 4], s[0, 3]))
        traj = build_leg(gen, pelvis_pos=p, pelvis_quat=fk["pelvis"]["quat"], target_xy=s[0, :2], target_yaw=ty,
                         obj_pos=obj, obj_quat=pol.state_cmd.obj_quat.copy(), box_half_dims=pol.box_dims, stand_frames=10)
        _commit(pol, traj, ty)
        return "walk"
    info.update(entry_err=dp, clip=clip)
    s = blend_in(s, p[:2], yaw)
    goal = np.r_[goal_xy, obj[2]].astype(np.float32)
    traj, ty, inf = plan_to_reference(s, CONTROL_HZ, pelvis_pos=p, ball_pos=obj, goal_pos=goal,
                                      ball_quat=pol.state_cmd.obj_quat.copy())
    if traj is None:
        raise RuntimeError(f"kick clip refused: {inf['reason']}")
    _commit(pol, traj, ty)
    return "kick"


def run_job(job: dict) -> dict:
    os.chdir(OC)
    import mujoco
    import run_skill_omnicontact as rs
    from policy.omnicontact import CFgen_meta6_kickball as kickmod
    from policy.omnicontact import dfu_state

    rng = np.random.default_rng(job["seed"])
    lib = KickLibrary(stats=STATS if job.get("clip_stats") else None)
    thr = float(job["thr"])
    cfg = dict(FIXED)
    for k, (lo, hi) in TAP_RANGES.items():
        cfg[k] = int(rng.integers(lo, hi + 1)) if isinstance(lo, int) else float(rng.uniform(lo, hi))
    if job.get("fast"):                                # shorter pauses between taps
        cfg["settle_frames"] = int(rng.integers(4, 13))
        cfg["recover_frames"] = int(rng.integers(15, 26))
    cfg.update({k: v for k, v in job.get("tap", {}).items() if v is not None})
    r0, th = rng.uniform(0.8, 1.5), rng.uniform(-np.pi, np.pi)
    ball = np.array([r0 * np.cos(th), r0 * np.sin(th)])
    phi = float(job.get("dir", rng.uniform(-np.pi, np.pi)))
    u = np.array([np.cos(phi), np.sin(phi)])
    # the goal is far enough away for at least one tap; the switching rule: kick once the ball is within thr of it
    target = ball + (thr + rng.uniform(0.3, float(job["extra"]))) * u

    # the first tap uses CFgen's approach: patch the generator CFgen creates in _prepare_episode
    orig_generate = kickmod.CfGenKickBall.generate

    def first_generate(self, pelvis_pos, pelvis_quat, obj_pos, obj_quat, box_half_dims=np.array([.15, .15, .15]),
                       target_obj_pos=None, task="kickball"):
        return generate_tap(self, cfg, pelvis_pos=np.asarray(pelvis_pos, np.float32).reshape(3),
                            pelvis_quat=pelvis_quat, obj_pos=np.asarray(obj_pos, np.float32).reshape(3),
                            obj_quat=obj_quat, box_half_dims=box_half_dims,
                            target_obj_pos=np.asarray(target_obj_pos, np.float32).reshape(3), first=True)
    kickmod.CfGenKickBall.generate = first_generate
    argv = ["dribble", "--reference-source", "CFgen", "--task", "kickball",
            "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}", "--goal-pos", f"{target[0]:.4f}", f"{target[1]:.4f}",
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
    qadr = m.jnt_qposadr[m.body_jntadr[bid]]
    rfoot_bodies = {m.body(n).id for n in ("right_ankle_roll_link", "right_ankle_pitch_link")}

    ren = frames = None
    if job.get("video"):
        m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
        for g in range(m.ngeom):
            if (m.geom(g).name or "").startswith("ref_"):
                m.geom_rgba[g, 3] = 0.0
        ren = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.elevation, cam.azimuth = 4.2, -20.0, np.degrees(phi) + 90.0
        frames = []
    every = max(1, int(round(1.0 / (25.0 * m.opt.timestep))))    # the runner's physics step (0.005 s), not the xml's

    segs, cur = [], dict(frame_idx=[], ball_p=[], ball_v=[], pelvis=[], touch_ticks=[], cmd_dir=[])
    max_taps = int(job.get("max_taps", 8))
    taps, stage, info = [], "tap", dict(switch_dist=np.nan, entry_err=np.nan, walked=False, clip=-1, switch_seg=-1,
                                          _top=int(job.get("top", 8)))
    tick, fell, lost, minz = 0, False, False, 9.0
    tap_start_ball = d.xpos[bid][:2].copy()
    bump_rng = np.random.default_rng(job["seed"] + 999)          # its own numbers: the layouts stay the same
    bump_after = int(bump_rng.integers(1, 3)) if job.get("bump") else 0
    max_steps = int((8.0 * max_taps + 25.0) / m.opt.timestep)
    end_tick = None
    keys = ("ref_base_pos", "ref_base_quat", "ref_left_ankle_future_pos", "ref_right_ankle_future_pos",
            "ref_contact", "dof_pos", "ref_phase")

    def close_segment():
        if cur["frame_idx"]:
            segs.append(dict(stage=stage, traj={k: np.asarray(getattr(pol, k)).copy() for k in keys},
                             **{k: list(v) for k, v in cur.items()}))
        for v in cur.values():
            v.clear()

    for k in range(max_steps):
        if k % r.control_decimation == 0:
            n_ref = len(pol.ref_left_wrist_pos)
            if end_tick is None and pol.counter_step >= n_ref - 2:        # this piece of the reference is done
                if stage == "tap":
                    ball_now = d.xpos[bid][:2].copy()
                    dv = ball_now - tap_start_ball
                    taps.append(dict(touched=bool(cur["touch_ticks"]), moved=float(np.linalg.norm(dv)),
                                     along=float(dv @ u)))
                    close_segment()
                    bumped = bool(bump_after) and len(taps) >= bump_after
                    if bumped:                                            # a bad tap: the ball is suddenly anywhere
                        for _ in range(100):                              # around the robot, also behind it
                            q, w = bump_rng.uniform(0.35, 1.7), bump_rng.uniform(-np.pi, np.pi)
                            ball = d.qpos[:2] + q * np.array([np.cos(w), np.sin(w)])
                            if 1.0 < np.linalg.norm(target - ball) < thr + 2.5:
                                break
                        else:
                            raise RuntimeError("no room for the bumped ball")
                        d.qpos[qadr:qadr + 2] = ball
                        d.qvel[vadr:vadr + 6] = 0.0
                        mujoco.mj_forward(m, d)
                        segs, taps, tick, bump_after = [], [], 0, 0       # the episode starts here
                        ball_now = ball.copy()
                    r._sync_state_cmd_from_mj()
                    rest = rest_point(d.xpos[bid][:2], d.qvel[vadr:vadr + 2])
                    dist = float(np.linalg.norm(target - rest))
                    if dist <= thr:                                       # THE SWITCH: close enough, kick now
                        info.update(switch_dist=dist, switch_seg=len(segs))
                        stage = start_kick(pol, lib, rest, target, rng, info, walk_ok=True)
                    elif len(taps) >= max_taps:
                        end_tick = tick
                    else:
                        u = (target - rest) / max(dist, 1e-6)
                        pol.goal_pos = pol.goal_pos.copy()
                        pol.goal_pos[:2] = rest + 30.0 * u                # re-aim at the goal
                        _plan_tap(pol, cfg, first=bumped, ball_vel=d.qvel[vadr:vadr + 3].copy())
                        tap_start_ball = ball_now
                elif stage == "walk":
                    close_segment()
                    r._sync_state_cmd_from_mj()
                    stage = start_kick(pol, lib, d.xpos[bid][:2].copy(), target, rng, info, walk_ok=False)
                elif stage == "kick" and job.get("stand_end"):
                    close_segment()
                    r._sync_state_cmd_from_mj()
                    stage = start_stand(pol)
                else:                                     # done; the 0.5 s after it stay in the same piece
                    end_tick = tick
            if end_tick is not None and tick - end_tick > 25:
                break
            f_now = min(int(pol.counter_step), len(pol.ref_left_wrist_pos) - 1)
            cur["frame_idx"].append(f_now)
            cur["ball_p"].append(d.xpos[bid].copy())
            cur["ball_v"].append(d.qvel[vadr:vadr + 3].copy())
            cur["pelvis"].append(d.qpos[:3].copy())
            cur["cmd_dir"].append(float(np.arctan2(u[1], u[0])))
            if end_tick is None:
                r._run_policy_tick()
            tick += 1
            if stage in ("tap", "walk") and np.linalg.norm(d.xpos[bid][:2] - d.qpos[:2]) > 2.5:
                lost = True
                break
        d.ctrl[:] = r._pd_control()
        mujoco.mj_step(m, d)
        minz = min(minz, float(d.qpos[2]))
        if minz < 0.45:
            fell = True
            break
        for c in d.contact[:d.ncon]:
            if gid in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == gid else c.geom1
                if m.body_rootid[m.geom_bodyid[o]] == root:
                    if not cur["touch_ticks"] or cur["touch_ticks"][-1] != tick:
                        cur["touch_ticks"].append(tick)
                    break
        if frames is not None and k % every == 0:       # 25 fps of simulated time
            cam.lookat[:] = 0.5 * (d.qpos[:3] + d.xpos[bid]) + np.array([0, 0, 0.1])
            ren.update_scene(d, camera=cam)
            frames.append(ren.render().copy())
    close_segment()

    from g1_4d.kick_outcome import outcome
    from g1_4d.skill_labels import KICK, TAP, from_phases
    states, pel, phases, skill, piece, touches, n0 = [], [], [], [], [], [], 0
    kick = dict(outcome="none", kick_speed=0.0, kick_tick=-1)
    for q, s in enumerate(segs):
        fi = np.asarray(s["frame_idx"])
        x = dfu_state.full_states_from_reference(s["traj"], fi, np.asarray(s["ball_p"]), np.asarray(s["ball_v"]))
        ph = np.asarray(s["traj"]["ref_phase"]).reshape(-1)[fi].astype(np.int16)
        if s["stage"] == "kick":
            t = [c - n0 for c in s["touch_ticks"]]
            kick = outcome(x, bool(t), t[0] if t else -1)
            g = target - x[0, 11:13]
            k0 = kick["kick_tick"]
            if k0 >= 0:
                m1 = x[min(len(x) - 1, k0 + 50), 11:13] - x[k0, 11:13]
                kick["goal_err"] = float(np.degrees(abs(np.arctan2(m1[0] * g[1] - m1[1] * g[0], m1 @ g))))
            kick["min_goal_dist"] = float(np.linalg.norm(x[:, 11:13] - target, axis=1).min())
            info["switch_tick"] = n0
        states.append(x)
        pel.append(np.asarray(s["pelvis"], np.float32))
        phases.append(ph)
        skill.append(from_phases(x, ph, swing_label=KICK if s["stage"] == "kick" else TAP))
        piece.append(np.full(len(x), dict(tap=0, walk=1, kick=2, stand=3)[s["stage"]], np.int8))
        n0 += len(x)
    touched = int(sum(t["touched"] for t in taps))
    good = (not fell and not lost and touched == len(taps) and kick["outcome"] == "kick"
            and kick.get("goal_err", 180.0) <= 45.0)
    info.pop("_walk_to", None)
    info.pop("_top", None)
    out = dict(ep_id=job["ep_id"], seed=job["seed"], thr=thr, states=np.concatenate(states).astype(np.float32),
               pelvis_sim=np.concatenate(pel), phase=np.concatenate(phases), skill=np.concatenate(skill),
               piece=np.concatenate(piece), ball_start=ball, target=target, fell=fell, lost=lost, taps=taps,
               n_taps=len(taps), taps_touched=touched, outcome=kick["outcome"], kick_speed=float(kick["kick_speed"]),
               goal_err=float(kick.get("goal_err", 180.0)), min_goal_dist=float(kick.get("min_goal_dist", np.nan)),
               good=bool(good), **info)
    if frames is not None:
        out["frames"] = frames
    return out


def _safe(job):
    try:
        return run_job(job)
    except Exception:
        return dict(ep_id=job["ep_id"], error=traceback.format_exc())


def save(ok, path):
    L = np.array([len(r["states"]) for r in ok], np.int64)
    term = np.zeros(int(L.sum()), bool)
    term[np.cumsum(L) - 1] = True
    cat = lambda k: np.concatenate([r[k] for r in ok])  # noqa: E731
    col = lambda k, t=None: np.array([r.get(k, -1) for r in ok], t)  # noqa: E731
    np.savez_compressed(
        path, observations=cat("states"), terminals=term, ep_length=L, phase=cat("phase"), skill=cat("skill"),
        piece=cat("piece"), ep_goal=np.stack([np.r_[r["target"], 0.1] for r in ok]).astype(np.float32),
        ep_ball_start=np.stack([r["ball_start"] for r in ok]), ep_source=np.array(["dribble_kick"] * len(ok)),
        ep_good=col("good", bool), ep_fell=col("fell", bool), ep_lost=col("lost", bool), ep_seed=col("seed"),
        ep_switch_thr=col("thr", np.float32), ep_switch_dist=col("switch_dist", np.float32),
        ep_switch_tick=col("switch_tick", np.int64), ep_walked=col("walked", bool), ep_clip_idx=col("clip"),
        ep_entry_err=col("entry_err", np.float32), ep_n_taps=col("n_taps"), ep_taps_touched=col("taps_touched"),
        ep_outcome=col("outcome"), ep_kick_speed=col("kick_speed", np.float32), ep_goal_err=col("goal_err", np.float32),
        ep_min_goal_dist=col("min_goal_dist", np.float32), control_hz=np.array(CONTROL_HZ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--thr", type=float, nargs="+", default=[3.0], help="switching distance(s) ball-goal in m; "
                    "several values are cycled over the episodes")
    ap.add_argument("--extra", type=float, default=2.0, help="the ball starts up to this far beyond the threshold")
    ap.add_argument("--stand-end", action="store_true", help="end with a step to a normal stand instead of the clip's last pose")
    ap.add_argument("--clip-stats", action="store_true", help="prefer clips that gave kicks before (kick_library.py stats)")
    ap.add_argument("--top", type=int, default=8, help="draw the clip from this many best-fitting entry points")
    ap.add_argument("--bump", action="store_true", help="recovery data: after 1-2 taps the ball is put at a random place "
                    "0.35-1.7 m around the robot; only what follows is saved")
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("I", "N"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", type=int, default=0, help="render the first N episodes to mp4 next to --out")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jobs = [dict(ep_id=i, seed=a.seed * 1000003 + i, thr=a.thr[i % len(a.thr)], extra=a.extra, video=i < a.video,
                 stand_end=a.stand_end, clip_stats=a.clip_stats, top=a.top, bump=a.bump)
            for i in range(a.n)]
    if a.shard:
        jobs = jobs[a.shard[0]::a.shard[1]]
    t0 = time.time()
    from g1_4d.pool_batches import run_batched
    res = run_batched(_safe, jobs, out + ".parts", a.workers)
    ok = [r for r in res if "error" not in r]
    for r in res:
        if "error" in r:
            print(f"[dribble_kick] ep {r['ep_id']} ERROR\n{r['error']}")
            continue
        print(f"[dribble_kick] ep {r['ep_id']:3d} good={r['good']!s:5s} thr {r['thr']:.1f} taps {r['taps_touched']}/{r['n_taps']} "
              f"switch at {r['switch_dist']:.2f} m walked={r['walked']!s:5s} entry err {r['entry_err']:.2f} -> {r['outcome']} "
              f"{r['kick_speed']:.2f} m/s, {r['goal_err']:.0f} deg off, closest to goal {r['min_goal_dist']:.2f} m "
              f"fell={r['fell']} lost={r['lost']}", flush=True)
        if "frames" in r:
            import imageio.v2 as imageio
            from g1_4d.render_gen_kick import caption
            txt = (f"{r['n_taps']} taps, switch at {r['switch_dist']:.1f} m (rule {r['thr']:.0f} m) -> {r['outcome']} "
                   f"{r['kick_speed']:.1f} m/s, {r['goal_err']:.0f} deg off")
            imageio.mimsave(f"{os.path.splitext(out)[0]}_ep{r['ep_id']:03d}_{'good' if r['good'] else 'bad'}.mp4",
                            [caption(f, txt) for f in r.pop("frames")], fps=25, macro_block_size=1)
    if ok:
        save(ok, out)
    for t in sorted({r["thr"] for r in ok}):
        q = [r for r in ok if r["thr"] == t]
        sw = [r for r in q if r["outcome"] != "none"]
        print(f"[dribble_kick] thr {t:.1f}: {len(q)} eps | reached the switch {len(sw)} | strict kick "
              f"{sum(r['outcome'] == 'kick' for r in q)} | good {sum(r['good'] for r in q)} | fell {sum(r['fell'] for r in q)} "
              f"| lost {sum(r['lost'] for r in q)} | taps p50 {np.median([r['n_taps'] for r in q]):.0f}", flush=True)
    print(f"[dribble_kick] {sum(r['good'] for r in ok)}/{len(ok)} good, {len(res) - len(ok)} errors, "
          f"{time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
