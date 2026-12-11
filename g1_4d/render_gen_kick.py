"""Render generated kick variants to video (same clip building and replay as gen_kicks.py).

For one human clip: original, mirrored, ball still, ball still + mirrored, 1.25x speed;
for one CFgen episode: original (right foot) and mirrored (left foot). Each is simulated with
CF-Track in MuJoCo and rendered; a labelled grid video puts them side by side.

    MUJOCO_GL=egl python g1_4d/render_gen_kick.py --clip case3_kick_right/kick_ball_xx_000.npz --cfgen-ep 12 \
        --out runs/videos/gen_demo
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(OC, "deploy_omnicontact"))
sys.path.insert(0, OC)
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")

from g1_4d.gen_kicks import CFGEN_SRC, HF_CLIPS, label, make_clip  # noqa: E402


def simulate_and_render(clip, width, height, fps, extra_seconds=3.0, rolling_friction=0.0175):
    import mujoco
    import run_skill_omnicontact as rs
    cwd = os.getcwd()
    os.chdir(OC)
    tmp = tempfile.mkdtemp(prefix="render_")
    npz = os.path.join(tmp, "clip.npz")
    np.savez(npz, **clip)
    b0 = clip["object_pos_w"][0]
    argv = ["render", "--reference-source", "NPZmotion", "--npz-dir", npz, "--task", "kickball",
            "--init-pos", f"{b0[0]:.4f}", f"{b0[1]:.4f}", "--goal-pos", f"{b0[0]:.4f}", f"{b0[1]:.4f}",
            "--headless", "--stop-when-done", "--disable-replan", "--ball-rolling-friction", str(rolling_friction)]
    old = sys.argv
    sys.argv = argv
    try:
        r = rs.OmniContactRunner(rs.parse_args())
    finally:
        sys.argv = old
    r._prepare_episode()
    m, d, pol = r.m, r.d, r.policy
    bid = m.body("ball").id
    gid, root = m.geom("ball_geom").id, m.body("pelvis").rootid
    jadr = m.body_jntadr[bid]
    vadr, qadr = m.jnt_dofadr[jadr], m.jnt_qposadr[jadr]
    foot = np.flatnonzero(clip["contact_info"][:, :2, 0].max(1) > 0.5)
    release = int(foot[0]) - 5 if len(foot) else 0
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    for g in range(m.ngeom):          # hide the yellow reference ghosts (not moved in this loop, no physics)
        if (m.geom(g).name or "").startswith("ref_"):
            m.geom_rgba[g, 3] = 0.0
    ren = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 3.0, -18.0
    n_ref = len(pol.ref_base_pos)
    frames, touched, done_at, minz = [], False, None, 9.0
    ball_hist, yaw_hist, first_touch = [], [], -1
    every = max(1, int(round(1.0 / (fps * m.opt.timestep))))
    start_ball = None
    yaw0 = None
    for k in range(int((n_ref / 50.0 + extra_seconds + 2) / m.opt.timestep)):
        if k % r.control_decimation == 0:
            f_now = min(int(pol.counter_step), n_ref - 1)
            if f_now < release:
                d.qpos[qadr:qadr + 3] = clip["object_pos_w"][f_now]
                d.qpos[qadr + 3:qadr + 7] = clip["object_quat_w"][f_now]
                d.qvel[vadr:vadr + 3] = clip["object_lin_vel_w"][f_now]
                d.qvel[vadr + 3:vadr + 6] = clip["object_ang_vel_w"][f_now]
                mujoco.mj_forward(m, d)
            r._run_policy_tick()
            r._handle_policy_tick_postprocess()
            if done_at is None and r._should_stop_when_done():
                done_at = k
        if done_at is not None and (k - done_at) * m.opt.timestep > extra_seconds:
            break
        d.ctrl[:] = r._pd_control()
        mujoco.mj_step(m, d)
        minz = min(minz, float(d.qpos[2]))
        if not touched and min(int(pol.counter_step), n_ref - 1) >= release:
            for c in d.contact[:d.ncon]:
                if gid in (c.geom1, c.geom2):
                    o = c.geom2 if c.geom1 == gid else c.geom1
                    if m.body_rootid[m.geom_bodyid[o]] == root:
                        touched = True
                        first_touch = len(ball_hist) - 1
                        break
        if k % r.control_decimation == 0:
            ball_hist.append(np.r_[d.xpos[bid], d.qvel[vadr:vadr + 3]])
            yaw_hist.append(d.qpos[3:7].copy())
        if k % every == 0:
            if yaw0 is None:      # camera side-on to the robot's start heading, fixed for the clip
                q = d.qpos[3:7]
                yaw0 = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
                start_ball = d.xpos[bid].copy()
            cam.lookat[:] = 0.5 * (d.qpos[:3] + d.xpos[bid]) + np.array([0, 0, 0.1])
            cam.azimuth = yaw0 + 90.0
            ren.update_scene(d, camera=cam)
            frames.append(ren.render().copy())
    os.chdir(cwd)
    end_ball = d.xpos[bid].copy()
    # outcome from the simulated ball (same rule as the dataset labels)
    from g1_4d.kick_outcome import outcome
    bh, qh = np.asarray(ball_hist), np.asarray(yaw_hist)
    xs = np.zeros((len(bh), 53), np.float32)
    yaw = np.arctan2(2 * (qh[:, 0] * qh[:, 3] + qh[:, 1] * qh[:, 2]), 1 - 2 * (qh[:, 2] ** 2 + qh[:, 3] ** 2))
    xs[:, 3], xs[:, 4] = np.cos(yaw), np.sin(yaw)
    xs[:, 11:14], xs[:, 14:16] = bh[:, :3], bh[:, 3:5]
    oc = outcome(xs, touched, first_touch)
    return frames, dict(outcome=oc["outcome"], kick_label=oc["kick_label"], kick_speed=round(oc["kick_speed"], 2),touched=touched, first_touch=first_touch, fell=minz < 0.45,
                        ball_moved_m=round(float(np.linalg.norm(end_ball[:2] - start_ball[:2])), 2))


def caption(frame, text):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return frame
    im = Image.fromarray(frame)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    dr.rectangle([0, 0, im.width, 34], fill=(0, 0, 0))
    dr.text((8, 5), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="case3_kick_right/kick_ball_10_201525_000.npz",
                    help="HF clip relative to the soccer clips folder")
    ap.add_argument("--cfgen-ep", type=int, default=12, help="episode index of a CFgen kick in the big file")
    ap.add_argument("--angle", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "videos", "gen_demo"))
    args = ap.parse_args()
    import imageio.v2 as imageio
    os.makedirs(args.out, exist_ok=True)
    src = os.path.join(HF_CLIPS, args.clip)
    base = dict(src_clip=src, clip_name=args.clip, angle=args.angle)
    variants = [("human kick (original)", dict(base, variant="hf")),
                ("mirrored", dict(base, variant="hf_mirror", mirror=True)),
                ("ball lying still", dict(base, variant="hf_still", still=True)),
                ("still + mirrored", dict(base, variant="hf_still_mirror", still=True, mirror=True)),
                ("1.25x speed, still", dict(base, variant="hf_speed", still=True, speed=1.25))]
    # CFgen episode -> its 53D states file
    d = np.load(CFGEN_SRC)
    L = d["ep_length"]
    st = np.concatenate([[0], np.cumsum(L)[:-1]])
    cf_idx = [i for i in range(len(L)) if str(d["ep_source"][i]) == "cfgen"][args.cfgen_ep]
    cpath = os.path.join(args.out, "cfgen_src.npz")
    np.savez(cpath, x=d["observations"][st[cf_idx]:st[cf_idx] + L[cf_idx]])
    variants += [("CFgen walk-up (right foot)", dict(variant="cfgen", cfgen_states=cpath)),
                 ("NEW: CFgen mirrored (left foot)", dict(variant="cfgen_mirror", cfgen_states=cpath, mirror=True))]

    clips_out, summary = [], {}
    for title, job in variants:
        clip = make_clip(job)
        frames, info = simulate_and_render(clip, args.width, args.height, args.fps)
        name = job["variant"]
        imageio.mimsave(os.path.join(args.out, f"{name}.mp4"), frames, fps=args.fps, macro_block_size=1)
        summary[name] = dict(title=title, **info)
        tag = {"kick": f"KICK {info['kick_label']} {info['kick_speed']} m/s", "touch": "touch only, no kick",
               "miss": "MISS, no contact"}[info["outcome"]]
        clips_out.append((f"{title}: {tag}", frames))
        print(f"[render] {name}: {info}", flush=True)
    # grid: human variants on the first row(s), CFgen pair on the last
    n = max(len(f) for _, f in clips_out)
    blank = np.zeros_like(clips_out[0][1][0])
    cols = 4
    rows = [clips_out[:4], clips_out[4:]]
    grid = []
    for t in range(n):
        lines = []
        for row in rows:
            tiles = [caption(f[min(t, len(f) - 1)], ttl) for ttl, f in row]
            tiles += [blank] * (cols - len(tiles))
            lines.append(np.concatenate(tiles, axis=1))
        grid.append(np.concatenate(lines, axis=0))
    imageio.mimsave(os.path.join(args.out, "all_variants.mp4"), grid, fps=args.fps, macro_block_size=1)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(f"[render] saved {args.out}/all_variants.mp4", flush=True)


if __name__ == "__main__":
    main()
