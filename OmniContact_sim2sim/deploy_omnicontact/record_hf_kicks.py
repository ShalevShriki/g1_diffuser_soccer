"""Replay OmniContact human kick clips (Hugging Face lightcone02/OmniContact-Dataset) in the
simulator with CFtrack and record diffusion-planner training episodes.

For every clip and every augmentation:
  1. resample the clip from its fps (90) to the 50 Hz control rate;
  2. move it so the robot starts at the origin and rotate it about z (augmentation 0 = no
     rotation); set the ball on the floor for the simulator's 0.1 m ball;
  3. run it with --reference-source NPZmotion (CFtrack tracks the human motion) and the
     calibrated ball physics (--ball-rolling-friction);
  4. record 53D states (dfu_state.FULL_STATE_DIM): robot channels from the reference
     (ankles by forward kinematics, like the CFgen recordings), ball from the simulation.

Most kick clips are one-touch kicks: the ball is already rolling toward the person when the
clip starts (median 1.4-2 m/s) and the kick comes ~0.9 s later. Until shortly before the first
recorded foot-ball contact the simulated ball is therefore driven along the recorded ball path
(position and velocity); then it is released and the contact and everything after it are
simulated. Contacts are counted from the release on.

The "goal" of an episode is relabelled to where the simulated ball ended (hindsight), since
the human clips have no goal.

    python deploy_omnicontact/record_hf_kicks.py \
        --clips /home/projects/crml-prj10844/data/OmniContact-Dataset/npz_clips/soccer \
        --cases case1_kick_forward case2_kick_left case3_kick_right case5_pickball_kick \
        --augment 4 --workers 12 --out ~/g1_diffusion/data/g1soccer_hf.npz

Output has the same layout as record_kick_dataset.py (the comp_diffuser loader reads both).
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = Path(__file__).resolve().parent
CONTROL_HZ = 50.0
BALL_RADIUS = 0.1
ROLLING_FRICTION = 0.0175
RELEASE_EARLY = 5           # release the driven ball this many 50 Hz frames before the recorded kick   # matches the recorded ball deceleration (~1.0 m/s^2), see run_skill_omnicontact


# ------------------------------------------------------------------------------------- clip
def _nlerp(q: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Quaternion (…, 4) interpolation along axis 0 (hemisphere aligned, normalised lerp)."""
    q = np.array(q, dtype=np.float64)
    for i in range(1, len(q)):
        flip = np.sum(q[i] * q[i - 1], axis=-1) < 0
        q[i][flip] *= -1
    flat = q.reshape(len(q), -1)
    out = np.stack([np.interp(t_dst, t_src, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    out = out.reshape((len(t_dst),) + q.shape[1:])
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _lerp(x: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(len(x), -1)
    out = np.stack([np.interp(t_dst, t_src, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape((len(t_dst),) + x.shape[1:])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def prepare_clip(path: str, angle: float) -> dict:
    """Resample to 50 Hz, move the robot start to the origin, rotate by `angle` about z."""
    z = np.load(path, allow_pickle=False)
    fps = float(np.ravel(z["fps"])[0])
    T = len(z["joint_pos"])
    t_src = np.arange(T) / fps
    t_dst = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / CONTROL_HZ)
    n = len(t_dst)

    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    qz = np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
    origin = np.array([z["body_pos_w"][0, 0, 0], z["body_pos_w"][0, 0, 1], 0.0])

    def pos(x):        # world positions (…, 3)
        return (_lerp(x, t_src, t_dst) - origin) @ R.T

    def vec(x):        # world vectors (velocities)
        return _lerp(x, t_src, t_dst) @ R.T

    def quat(q):       # world orientations wxyz
        return _quat_mul(qz, _nlerp(q, t_src, t_dst))

    out = dict(
        fps=np.array([int(CONTROL_HZ)]),
        joint_pos=_lerp(z["joint_pos"], t_src, t_dst),
        joint_vel=_lerp(z["joint_vel"], t_src, t_dst),
        body_pos_w=pos(z["body_pos_w"]),
        body_quat_w=quat(z["body_quat_w"]),
        body_lin_vel_w=vec(z["body_lin_vel_w"]),
        body_ang_vel_w=vec(z["body_ang_vel_w"]),
        object_pos_w=pos(z["object_pos_w"]),
        object_quat_w=quat(z["object_quat_w"]),
        object_lin_vel_w=vec(z["object_lin_vel_w"]),
        object_ang_vel_w=vec(z["object_ang_vel_w"]),
        ee_pos_w=pos(z["ee_pos_w"]),
        ee_quat_w=quat(z["ee_quat_w"]),
    )
    # ball sits on the floor in the simulator (radius 0.1); the mocap ball centre is lower
    out["object_pos_w"][:, 2] += BALL_RADIUS - out["object_pos_w"][0, 2]
    # contacts: a 50 Hz frame is in contact if any source frame inside it was
    src = z["contact_info"].reshape(T, -1).astype(np.float32)
    idx = np.clip(np.searchsorted(t_src, t_dst), 0, T - 1)
    nxt = np.clip(np.searchsorted(t_src, t_dst + 1.0 / CONTROL_HZ), 1, T)
    out["contact_info"] = np.stack([src[i:max(j, i + 1)].max(0) for i, j in zip(idx, nxt)])[:, :, None]
    far = np.tile([[0.0, 0.0, -10.0]], (n, 1))      # box-task tables: unused, out of the way
    out["table1_pos_w"], out["table2_pos_w"] = far, far.copy()
    return {k: np.asarray(v, dtype=np.float32) if k != "fps" else v for k, v in out.items()}


# ----------------------------------------------------------------------------------- replay
def run_job(job: dict) -> dict:
    sys.path.insert(0, str(DEPLOY))
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import mujoco
    import run_skill_omnicontact as rs
    from policy.omnicontact import dfu_state as S
    from policy.omnicontact.CFgen_meta1_loco import KINEMATICS

    clip = prepare_clip(job["clip"], job["angle"])
    tmpdir = tempfile.mkdtemp(prefix="hfkick_", dir=job["tmp"])
    npz = os.path.join(tmpdir, "clip.npz")
    np.savez(npz, **clip)
    ball0 = clip["object_pos_w"][0]
    argv = ["hf", "--reference-source", "NPZmotion", "--npz-dir", npz, "--task", "kickball",
            "--init-pos", f"{ball0[0]:.4f}", f"{ball0[1]:.4f}", "--goal-pos", f"{ball0[0]:.4f}", f"{ball0[1]:.4f}",
            "--headless", "--stop-when-done", "--disable-replan",
            "--ball-rolling-friction", str(job["rolling_friction"])]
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
    root = m.body("pelvis").rootid
    jadr = m.body_jntadr[bid]
    vadr = m.jnt_dofadr[jadr]
    qadr = m.jnt_qposadr[jadr]
    foot = np.flatnonzero(clip["contact_info"][:, :2, 0].max(1) > 0.5)
    release = int(foot[0]) - RELEASE_EARLY if len(foot) else 0       # reference frame

    n_ref = len(pol.ref_base_pos)
    frame_idx, ball_p, ball_v, pelvis = [], [], [], []
    touched, first_touch, minz, tick, done = False, -1, 9.0, 0, False
    max_steps = int((n_ref / CONTROL_HZ + job["extra_seconds"]) / m.opt.timestep)
    for k in range(max_steps):
        if k % r.control_decimation == 0:
            f_now = min(int(pol.counter_step), n_ref - 1)
            if f_now < release:   # drive the ball along the recorded path until just before the kick
                d.qpos[qadr:qadr + 3] = clip["object_pos_w"][f_now]
                d.qpos[qadr + 3:qadr + 7] = clip["object_quat_w"][f_now]
                d.qvel[vadr:vadr + 3] = clip["object_lin_vel_w"][f_now]
                d.qvel[vadr + 3:vadr + 6] = clip["object_ang_vel_w"][f_now]
                mujoco.mj_forward(m, d)
            frame_idx.append(f_now)
            ball_p.append(d.xpos[bid].copy())
            ball_v.append(d.qvel[vadr:vadr + 3].copy())
            pelvis.append(d.qpos[:3].copy())
            r._run_policy_tick()
            r._handle_policy_tick_postprocess()
            tick += 1
            if r._should_stop_when_done():
                done = True
                break
        d.ctrl[:] = r._pd_control()
        mujoco.mj_step(m, d)
        minz = min(minz, float(d.qpos[2]))
        if not touched and frame_idx[-1] >= release:
            for c in d.contact[:d.ncon]:
                if gid in (c.geom1, c.geom2):
                    o = c.geom2 if c.geom1 == gid else c.geom1
                    if m.body_rootid[m.geom_bodyid[o]] == root:
                        touched, first_touch = True, tick
                        break
    try:
        os.remove(npz)
        os.rmdir(tmpdir)
    except OSError:
        pass

    fi = np.asarray(frame_idx)
    dof_mj = clip["joint_pos"][:, pol.lab2mj]                # reference joints, MuJoCo order
    base_p, base_q = clip["body_pos_w"][:, 0], clip["body_quat_w"][:, 0]
    la = np.zeros((n_ref, 3), np.float32)
    ra = np.zeros((n_ref, 3), np.float32)
    for i in range(n_ref):                                   # ankles by FK, as in the CFgen recordings
        fk = KINEMATICS.forward(dof_mj[i], base_p[i], base_q[i])
        la[i] = fk[S.LANKLE_BODY]["pos"]
        ra[i] = fk[S.RANKLE_BODY]["pos"]
    traj = dict(ref_base_pos=base_p, ref_base_quat=base_q, ref_left_ankle_future_pos=la,
                ref_right_ankle_future_pos=ra, ref_contact=clip["contact_info"][:, :, 0], dof_pos=dof_mj)
    states = S.full_states_from_reference(traj, fi, np.asarray(ball_p), np.asarray(ball_v))
    ball_start, ball_end = np.asarray(ball_p[0]), d.xpos[bid].copy()
    moved = float(np.linalg.norm(ball_end[:2] - ball_start[:2]))
    rec_end = clip["object_pos_w"][-1]
    return dict(
        states=states.astype(np.float32), actions=dof_mj[fi].astype(np.float32),
        pelvis_sim=np.asarray(pelvis, np.float32), clip=job["clip"], angle=job["angle"],
        goal=(ball_end if moved > 0.2 else rec_end).astype(np.float32),   # hindsight relabel
        ball_start=ball_start.astype(np.float32), ball_end=ball_end.astype(np.float32),
        ball_end_recorded=rec_end.astype(np.float32), touched=touched, first_touch=first_touch,
        fell=bool(min(p[2] for p in pelvis) < 0.45), done=done, release_frame=release,
    )


def safe_run(job):
    try:
        return run_job(job)
    except Exception:
        return dict(clip=job["clip"], angle=job["angle"], error=traceback.format_exc())


def save(results: list, path: str) -> None:
    sys.path.insert(0, str(ROOT))
    from policy.omnicontact import dfu_state as S
    ok = [r for r in results if "error" not in r]
    L = np.array([len(r["states"]) for r in ok], np.int64)
    term = np.zeros(int(L.sum()), bool)
    term[np.cumsum(L) - 1] = True
    names = list(S.STATE_NAMES) + ["pelvis_roll", "pelvis_pitch"] + [f"dof_{i}" for i in range(S.N_DOF)]
    np.savez_compressed(
        path,
        observations=np.concatenate([r["states"] for r in ok]),
        actions=np.concatenate([r["actions"] for r in ok]),
        terminals=term, ep_length=L,
        ep_goal=np.stack([r["goal"] for r in ok]), ep_ball_start=np.stack([r["ball_start"] for r in ok]),
        ep_ball_end=np.stack([r["ball_end"] for r in ok]),
        ep_ball_end_recorded=np.stack([r["ball_end_recorded"] for r in ok]),
        ep_touched=np.array([r["touched"] for r in ok]), ep_fell=np.array([r["fell"] for r in ok]),
        ep_first_contact_tick=np.array([r["first_touch"] for r in ok]),
        ep_reference_done=np.array([r["done"] for r in ok]),
        ep_release_frame=np.array([r["release_frame"] for r in ok]),
        ep_clip=np.array([os.path.relpath(r["clip"], os.path.dirname(os.path.dirname(r["clip"]))) for r in ok]),
        ep_angle=np.array([r["angle"] for r in ok], np.float32),
        ep_source=np.array(["hf"] * len(ok)),
        state_names=np.array(names), control_hz=np.array(CONTROL_HZ), frame_skip=np.array(S.FRAME_SKIP),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="/home/projects/crml-prj10844/data/OmniContact-Dataset/npz_clips/soccer")
    ap.add_argument("--cases", nargs="+", default=["case1_kick_forward", "case2_kick_left", "case3_kick_right",
                                                   "case5_pickball_kick"])
    ap.add_argument("--augment", type=int, default=4, help="rotations per clip (first one unrotated)")
    ap.add_argument("--max-clip-seconds", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (tests)")
    ap.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"),
                    help="process job i of every n (for Slurm arrays)")
    ap.add_argument("--rolling-friction", type=float, default=ROLLING_FRICTION)
    ap.add_argument("--extra-seconds", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    clips = []
    for case in args.cases:
        clips += sorted(glob.glob(os.path.join(args.clips, case, "*.npz")))
    keep = []
    for c in clips:
        with np.load(c) as z:
            if len(z["joint_pos"]) / float(np.ravel(z["fps"])[0]) <= args.max_clip_seconds:
                keep.append(c)
    if args.limit:
        keep = keep[:args.limit]
    rng = np.random.default_rng(args.seed)
    tmp = os.path.join(os.path.dirname(os.path.expanduser(args.out)) or ".", "tmp_hf")
    os.makedirs(tmp, exist_ok=True)
    jobs = []
    for c in keep:
        angles = [0.0] + list(rng.uniform(-np.pi, np.pi, max(0, args.augment - 1)))
        jobs += [dict(clip=c, angle=float(a), rolling_friction=args.rolling_friction, extra_seconds=args.extra_seconds,
                      tmp=tmp) for a in angles]
    i, n = args.shard
    jobs = jobs[i::n]
    print(f"[hf] {len(keep)} clips (<= {args.max_clip_seconds}s) x {args.augment} -> {len(jobs)} jobs in this shard", flush=True)
    t0 = time.time()
    from robust_pool import load_parts, run_jobs
    parts = os.path.expanduser(args.out) + ".parts"      # one file per finished job; reruns resume
    keys = [f"{k:05d}" for k in range(len(jobs))]
    for k, n_all, _ in run_jobs(safe_run, jobs, keys, parts, args.workers):
        if k % 20 == 0 or k == n_all:
            print(f"[hf] {k}/{n_all} done | {time.time() - t0:.0f}s", flush=True)
    results = load_parts(parts, keys)
    ok = [x for x in results if "error" not in x]
    print(f"[hf] {len(results)}/{len(jobs)} jobs have results | errors {len(results) - len(ok)} | "
          f"touched {sum(x['touched'] for x in ok)} | fell {sum(x['fell'] for x in ok)}", flush=True)
    errs = [x for x in results if "error" in x]
    for e in errs[:3]:
        print(f"[hf] ERROR {e['clip']}:\n{e['error']}")
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    save(results, out)
    print(f"[hf] saved {out}: {len(results) - len(errs)} episodes, {len(errs)} errors", flush=True)


if __name__ == "__main__":
    main()
