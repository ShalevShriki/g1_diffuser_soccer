"""Dribbling episodes: walk with the ball in one chosen direction, pushing it with small right-foot taps.

There is no dribbling in any of our data (the human clips are kicks, receives and hand carries), so this
builds it from the CFgen kick pieces (the same leg IK and walking blocks the robot already tracks):

    tap i:  walk straight to a stance just behind the ball (facing the dribble target),
            short settle, SMALL slow swing (short backswing, low lift), short recover
    then:   plan tap i+1 from wherever the robot and the ball are now, aimed at the same far target
            (so drift is corrected tap by tap)

CF-Track tracks each tap's reference in MuJoCo; the ball is plain physics. Every episode records the same
53D states as the kick data (record_kick_dataset.py) plus per-tap results, and is labelled from the
simulation (see dribble_quality):
    good dribble = no fall, every tap touched the ball, the ball never got > 1.5 m from the robot,
                   it moved >= 0.35 m per tap on average and stayed within 30 deg of the chosen direction.

    python g1_4d/gen_dribble.py --n 8 --workers 8 --video 4 --out runs/dribble_dev/dev.npz

v2 (2026-12-11, for a multi-skill planner): per-step `phase` (CFgen phase of the reference frame), `skill`
(skill_labels: stand / walk / tap) and `cmd_dir` (the commanded dribble direction, rad) are saved with the
states; `--turn-prob` changes the direction by 30-90 deg before a tap (dribbling with turns); `--n-taps-range`
samples the number of taps per episode. Quality is then judged per tap against that tap's direction.
"""
from __future__ import annotations

import argparse
import inspect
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
os.environ.setdefault("MUJOCO_GL", "egl")          # headless video rendering
CONTROL_HZ = 50.0

# tap parameters: each episode samples one value per key (uniform), so the data covers a range of taps
TAP_RANGES = dict(
    back_x=(0.12, 0.22),        # backswing: foot this far behind the ball (CFgen kick: 0.40)
    lift_z=(0.06, 0.09),        # backswing height (kick: 0.20)
    follow_x=(0.10, 0.20),      # follow-through past the ball centre (kick: 0.15)
    strike_frames=(22, 30),     # frames from backswing to follow-through (kick: 18) -> slower foot
    standoff=(0.26, 0.30),
    settle_frames=(8, 16),      # pause before the swing (kick: 60)
    recover_frames=(20, 30),    # (kick: 45)
)
FIXED = dict(lateral=0.08, weight_shift=0.025, forward_shift=0.0, foot_y=0.0, foot_yaw_deg=0.0, aim_degrees=0.0)


def _tap_canonical():
    """CFgen's canonical() kick with the backswing distance as a parameter (it is fixed at 0.4 m there)."""
    from policy.omnicontact import CFgen_kickball_cartesian as CK
    if hasattr(CK, "canonical_tap"):
        return CK.canonical_tap
    src = inspect.getsource(CK.canonical.__wrapped__)
    old = "back = np.array([-.4, foot_y, lift_z])"
    assert old in src, "CFgen canonical() changed; update gen_dribble.py"
    src = src.replace(old, "back = np.array([-back_x, foot_y, lift_z])")
    src = src.replace("def canonical(", "def canonical_tap(back_x, ")
    src = src.replace("@lru_cache(maxsize=256)\n", "")
    exec(compile(src, CK.__file__ + ":canonical_tap", "exec"), CK.__dict__)
    return CK.canonical_tap


def generate_tap(gen, cfg, *, pelvis_pos, pelvis_quat, obj_pos, obj_quat, box_half_dims, target_obj_pos, first):
    """One tap reference (CFgen blocks). first=True: the obstacle-aware approach of the kick generator."""
    from common.utils import quat_apply_batch, yaw_quat
    from policy.omnicontact.CFgen_kickball_cartesian import (DEFAULT_PELVIS_Z, _append_contactloco_recover,
                                                             _append_fk_block, _append_loco_walk,
                                                             _fk_reference_sequence_from_joints)
    canonical_tap = _tap_canonical()
    direction, orientation, yaw = gen._move_direction(obj_pos, pelvis_pos, target_obj_pos)
    bases, joints = canonical_tap(float(cfg["back_x"]), *(float(cfg[k]) if k != "strike_frames" else int(cfg[k])
                                                           for k in ("standoff", "lateral", "foot_y", "lift_z",
                                                                     "strike_frames", "weight_shift", "follow_x")),
                                  0.0, float(cfg["forward_shift"]), 0.0, float(cfg["foot_yaw_deg"]))
    bases = quat_apply_batch(orientation, bases.astype(np.float32))
    bases[:, :2] += np.asarray(obj_pos)[:2]
    stance = bases[0].copy()
    b = gen._new_builder()
    if first:
        intermediate = stance.copy()
        intermediate[:2] -= direction * .8
        gen._append_loco_approach_with_waypoints(
            b, phase_turn_to_walk=11, phase_walk=11, phase_turn_to_target=11,
            pelvis_start=pelvis_pos, pelvis_target=intermediate, yaw_start=yaw_quat(pelvis_quat),
            yaw_target=orientation, step_linear=gen.step_linear, step_angular=gen.step_angular,
            object_pos=obj_pos, object_quat=obj_quat, obstacle_half_dims=box_half_dims)
        start = b.last("base_p")
    else:
        # already behind the ball: turn in place to the new heading (small), then walk straight to the stance
        gen._append_loco_approach_with_waypoints(
            b, phase_turn_to_walk=11, phase_walk=11, phase_turn_to_target=11,
            pelvis_start=pelvis_pos, pelvis_target=np.r_[np.asarray(pelvis_pos)[:2], DEFAULT_PELVIS_Z],
            yaw_start=yaw_quat(pelvis_quat), yaw_target=orientation,
            step_linear=gen.step_linear, step_angular=gen.step_angular,
            object_pos=obj_pos, object_quat=obj_quat, obstacle_half_dims=box_half_dims)
        start = b.last("base_p")
    _append_loco_walk(b, 12, pelvis_start=start, pelvis_target=stance, yaw=orientation,
                      step_linear=gen.step_linear * .9, object_pos=obj_pos, object_quat=obj_quat)
    b.pad(12, contact=gen._contact0, count=int(cfg["settle_frames"]))
    quats = np.tile(orientation, (len(bases), 1))
    for phase, seg in [(13, slice(0, 25)), (14, slice(25, None))]:
        _append_fk_block(b, phase,
                         fk_refs=_fk_reference_sequence_from_joints(bases[seg], quats[seg], joints[seg]),
                         object_pos=obj_pos, object_quat=obj_quat,
                         contact=gen._contact0 if phase == 13 else gen._contact_rfoot)
    _append_contactloco_recover(b, 15, recover_frames=int(cfg["recover_frames"]), recover_contact=gen._contact0,
                                recover_pelvis_z=DEFAULT_PELVIS_Z)
    b.pad(16, contact=gen._contact0, count=5)
    return b.finalize(), yaw


BALL_DECEL = 1.0      # m/s^2, rolling ball on this floor (record_hf_kicks.py measured ~1.0)


def _plan_tap(pol, cfg, first, ball_vel=None):
    """Plan the next tap at the point where the (still rolling) ball will stop."""
    from policy.omnicontact.CFgen_meta6_kickball import CfGenKickBall
    from policy.omnicontact.CFgen_reference import commit_cfgen_reference
    if ball_vel is not None:
        v = np.asarray(ball_vel, np.float64)[:2]
        sp = float(np.linalg.norm(v))
        if sp > 0.05:
            pol.state_cmd.obj_pos = pol.state_cmd.obj_pos.copy()
            pol.state_cmd.obj_pos[:2] += v / sp * sp * sp / (2 * BALL_DECEL)
    fk = pol._get_fk_info()
    gen = CfGenKickBall(pad=5)
    pol.traj_generator = gen
    traj, yaw = generate_tap(gen, cfg, pelvis_pos=fk["pelvis"]["pos"], pelvis_quat=fk["pelvis"]["quat"],
                             obj_pos=pol.state_cmd.obj_pos.copy(), obj_quat=pol.state_cmd.obj_quat.copy(),
                             box_half_dims=pol.box_dims, target_obj_pos=pol.goal_pos.copy(), first=first)
    commit_cfgen_reference(pol, traj, yaw, pol.goal_pos.copy())
    pol.counter_step = 0
    pol.success, pol.switch_to_loco = "", False
    pol.policy_output.success, pol.policy_output.switch_to_loco = "", False


def run_job(job: dict) -> dict:
    os.chdir(OC)
    import mujoco
    import run_skill_omnicontact as rs
    from policy.omnicontact import CFgen_meta6_kickball as kickmod
    from policy.omnicontact import dfu_state

    rng = np.random.default_rng(job["seed"])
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
    target = ball + 30.0 * u                          # far point in the dribble direction (re-aimed every tap)
    turn_prob = float(job.get("turn_prob", 0.0))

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
        cam.distance, cam.elevation, cam.azimuth = 3.6, -20.0, np.degrees(phi) + 90.0
        frames = []
    every = max(1, int(round(1.0 / (25.0 * m.opt.timestep))))    # the runner's physics step (0.005 s), not the xml's

    segs, cur = [], dict(frame_idx=[], ball_p=[], ball_v=[], pelvis=[], touch_ticks=[], cmd_dir=[])
    if job.get("n_taps_range"):
        n_taps = int(rng.integers(job["n_taps_range"][0], job["n_taps_range"][1] + 1))
    else:
        n_taps = int(job.get("n_taps", 5))
    taps = []
    tick, fell, lost, minz = 0, False, False, 9.0
    tap_start_ball = d.xpos[bid][:2].copy()
    max_steps = int((8.0 * n_taps + 6.0) / m.opt.timestep)
    end_tick = None
    keys = ("ref_base_pos", "ref_base_quat", "ref_left_ankle_future_pos", "ref_right_ankle_future_pos",
            "ref_contact", "dof_pos", "ref_phase")

    def close_segment():
        if cur["frame_idx"]:
            segs.append(dict(traj={k: np.asarray(getattr(pol, k)).copy() for k in keys},
                             **{k: list(v) for k, v in cur.items()}))
        for v in cur.values():
            v.clear()

    for k in range(max_steps):
        if k % r.control_decimation == 0:
            n_ref = len(pol.ref_left_wrist_pos)
            if end_tick is None and pol.counter_step >= n_ref - 2:        # this tap's reference is done
                ball_now = d.xpos[bid][:2].copy()
                dv = ball_now - tap_start_ball
                taps.append(dict(touched=bool(cur["touch_ticks"]), moved=float(np.linalg.norm(dv)),
                                 along=float(dv @ u), dir=float(np.arctan2(u[1], u[0])),
                                 ang_err=float(np.degrees(abs(np.arctan2(dv[0] * u[1] - dv[1] * u[0], dv @ u))))
                                 if np.linalg.norm(dv) > 0.05 else 180.0))
                close_segment()
                if len(taps) >= n_taps:
                    end_tick = tick
                else:
                    r._sync_state_cmd_from_mj()
                    if len(taps) >= 2 and rng.random() < turn_prob:       # dribbling with a turn
                        phi = float(np.arctan2(u[1], u[0]) + rng.choice([-1, 1]) * np.radians(rng.uniform(30, 90)))
                        u = np.array([np.cos(phi), np.sin(phi)])
                        pol.goal_pos = pol.goal_pos.copy()
                        pol.goal_pos[:2] = ball_now + 30.0 * u
                    _plan_tap(pol, cfg, first=False, ball_vel=d.qvel[vadr:vadr + 3].copy())
                    tap_start_ball = ball_now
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
            if np.linalg.norm(d.xpos[bid][:2] - d.qpos[:2]) > 2.5:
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

    from g1_4d.skill_labels import TAP, from_phases
    states, pel, phases, cmd = [], [], [], []
    for s in segs:
        if not s["frame_idx"]:
            continue
        fi = np.asarray(s["frame_idx"])
        states.append(dfu_state.full_states_from_reference(s["traj"], fi,
                                                           np.asarray(s["ball_p"]), np.asarray(s["ball_v"])))
        pel.append(np.asarray(s["pelvis"], np.float32))
        phases.append(np.asarray(s["traj"]["ref_phase"]).reshape(-1)[fi].astype(np.int16))
        cmd.append(np.asarray(s["cmd_dir"], np.float32))
    states = np.concatenate(states).astype(np.float32)
    pel = np.concatenate(pel)
    phases = np.concatenate(phases)
    q = dribble_quality(states, pel, taps, u, fell, lost, n_taps)
    out = dict(ep_id=job["ep_id"], seed=job["seed"], states=states, pelvis_sim=pel, dir=float(cmd[0][0]),
               target=target, tap_cfg=cfg, taps=taps, fell=fell, lost=lost, ball_start=ball,
               phase=phases, skill=from_phases(states, phases, swing_label=TAP), cmd_dir=np.concatenate(cmd),
               n_turns=int(sum(abs(np.angle(np.exp(1j * (taps[i]["dir"] - taps[i - 1]["dir"])))) > 0.1
                               for i in range(1, len(taps)))), **q)
    if frames is not None:
        out["frames"] = frames
    return out


def dribble_quality(states, pel, taps, u, fell, lost, n_taps):
    """Per tap against that tap's commanded direction (episodes can turn): along = sum of per-tap progress,
    dir_err = median per-tap angle between the ball's move and the direction."""
    ball = states[:, 11:13]
    disp = ball[-1] - ball[0]
    along = float(sum(t["along"] for t in taps))
    side = float(abs(disp[0] * u[1] - disp[1] * u[0]))
    ang = float(np.median([t["ang_err"] for t in taps])) if taps else 180.0
    gap = float(np.linalg.norm(ball - pel[:, :2], axis=1).max())
    touched = int(sum(t["touched"] for t in taps))
    on_dir = float(np.mean([t["ang_err"] <= 45.0 and t["along"] > 0 for t in taps])) if taps else 0.0
    good = (not fell and not lost and len(taps) == n_taps and touched == n_taps and gap <= 1.5
            and along >= 0.35 * n_taps and ang <= 30.0 and on_dir >= 0.8)
    return dict(good=bool(good), along_m=round(along, 2), side_m=round(side, 2), dir_err_deg=round(ang, 1),
                max_gap_m=round(gap, 2), taps_done=len(taps), taps_touched=touched,
                tap_along_m=[round(t["along"], 2) for t in taps])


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
    np.savez_compressed(
        path, observations=np.concatenate([r["states"] for r in ok]), terminals=term, ep_length=L,
        phase=np.concatenate([r["phase"] for r in ok]), skill=np.concatenate([r["skill"] for r in ok]),
        cmd_dir=np.concatenate([r["cmd_dir"] for r in ok]),
        ep_n_turns=np.array([r["n_turns"] for r in ok]),
        ep_source=np.array(["dribble"] * len(ok)), ep_variant=np.array(["dribble"] * len(ok)),
        ep_dir=np.array([r["dir"] for r in ok], np.float64), ep_ball_start=np.stack([r["ball_start"] for r in ok]),
        ep_target=np.stack([r["target"] for r in ok]), ep_good=np.array([r["good"] for r in ok]),
        ep_fell=np.array([r["fell"] for r in ok]), ep_lost=np.array([r["lost"] for r in ok]),
        ep_along_m=np.array([r["along_m"] for r in ok], np.float32),
        ep_dir_err_deg=np.array([r["dir_err_deg"] for r in ok], np.float32),
        ep_max_gap_m=np.array([r["max_gap_m"] for r in ok], np.float32),
        ep_taps_done=np.array([r["taps_done"] for r in ok]), ep_taps_touched=np.array([r["taps_touched"] for r in ok]),
        ep_tap_cfg=np.array([json.dumps(r["tap_cfg"]) for r in ok]), ep_seed=np.array([r["seed"] for r in ok]),
        control_hz=np.array(CONTROL_HZ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--n-taps", type=int, default=5)
    ap.add_argument("--n-taps-range", type=int, nargs=2, default=None, help="sample the number of taps per episode")
    ap.add_argument("--turn-prob", type=float, default=0.0, help="chance of a 30-90 deg direction change before a tap")
    ap.add_argument("--fast", action="store_true", help="shorter pauses: settle 4-12, recover 15-25 frames")
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("I", "N"), help="episodes i::N (cluster)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", type=int, default=0, help="render the first N episodes to mp4 next to --out")
    ap.add_argument("--tap", default="{}", help="JSON overrides of the tap parameters (dev)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tap = json.loads(args.tap)
    if args.fast:
        tap.setdefault("settle_frames", None)
        tap.setdefault("recover_frames", None)
    jobs = [dict(ep_id=i, seed=args.seed * 1000003 + i, n_taps=args.n_taps, n_taps_range=args.n_taps_range,
                 turn_prob=args.turn_prob, fast=args.fast, video=i < args.video, tap=tap) for i in range(args.n)]
    if args.shard:
        jobs = jobs[args.shard[0]::args.shard[1]]
    t0 = time.time()
    from g1_4d.pool_batches import run_batched          # crash-safe, resumable (see pool_batches.py)
    res = run_batched(_safe, jobs, out + ".parts", args.workers)
    for r in res:
        if "error" in r:
            print(f"[dribble] ep {r['ep_id']} ERROR\n{r['error']}")
            continue
        print(f"[dribble] ep {r['ep_id']:3d} good={r['good']!s:5s} along={r['along_m']:5.2f} m dir_err={r['dir_err_deg']:5.1f} "
              f"gap={r['max_gap_m']:.2f} taps {r['taps_touched']}/{r['taps_done']} per-tap {r['tap_along_m']} "
              f"fell={r['fell']} lost={r['lost']}", flush=True)
        if "frames" in r:
            import imageio.v2 as imageio
            from g1_4d.render_gen_kick import caption
            txt = (f"dribble {'GOOD' if r['good'] else 'bad'}: ball {r['along_m']:.1f} m along, "
                   f"{r['taps_touched']}/{r['taps_done']} taps, dir err {r['dir_err_deg']:.0f} deg")
            imageio.mimsave(os.path.splitext(out)[0] + f"_ep{r['ep_id']:03d}.mp4",
                            [caption(f, txt) for f in r.pop("frames")], fps=25, macro_block_size=1)
    ok = [r for r in res if "error" not in r]
    if ok:
        save(res, out)
    print(f"[dribble] {sum(r['good'] for r in ok)}/{len(ok)} good, {len(res) - len(ok)} errors, "
          f"{time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
