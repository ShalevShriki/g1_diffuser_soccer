"""Videos of the full pipeline: a saved diffusion plan (full_eval.py plan) -> DFgen_direct -> CF-Track -> MuJoCo.

Runs a plan exactly like `full_eval.py sim` (same runner arguments, FixedPlan in place of the planner socket)
and records frames. The plan is drawn into the scene: planned pelvis path (blue dots), planned ball path
(orange dots), goal (green). The caption says the strict outcome (kick_outcome.py) of this run.

    python g1_4d/render_full_eval.py --plans runs/full_eval/plans_4d_plan_kicks.npz \
        --sim runs/full_eval/sim_final.json --arm 4d_kicks --pick kick:3,touch:1,miss:1 --out runs/videos/full_4d
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(OC, "deploy_omnicontact"))
sys.path.insert(0, OC)
os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")


def _sphere(scn, pos, size, rgba):
    import mujoco
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]), np.asarray(pos, np.float64),
                        np.eye(3).reshape(-1), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def render_episode(plan, ball, goal, seed, plan_hz, seconds=16.0, width=720, height=480, fps=25):
    import mujoco
    import run_skill_omnicontact as rs
    from record_kick_dataset import FixedPlan
    os.chdir(OC)
    argv = ["render", "--reference-source", "Diffusion", "--task", "kickball",
            "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}", "--goal-pos", f"{goal[0]:.4f}", f"{goal[1]:.4f}",
            "--headless", "--stop-when-done", "--disable-replan", "--seed", str(seed % (2**31)),
            "--dfu-mode", "direct", "--ball-rolling-friction", "0.0175"]
    old = sys.argv
    sys.argv = argv
    try:
        r = rs.OmniContactRunner(rs.parse_args())
    finally:
        sys.argv = old
    r.policy.dfu_planner = FixedPlan(plan, plan_hz=plan_hz)
    r._prepare_episode()
    m, d, pol = r.m, r.d, r.policy
    info = {k: v for k, v in dict(getattr(pol, "dfu_last_info", {}) or {}).items() if k != "generator"}
    for g in range(m.ngeom):                                  # hide the yellow reference ghosts
        if (m.geom(g).name or "").startswith("ref_"):
            m.geom_rgba[g, 3] = 0.0
    m.vis.global_.offwidth, m.vis.global_.offheight = width, height
    ren = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    gdir = np.asarray(goal[:2]) - np.asarray(ball[:2])
    cam.azimuth = float(np.degrees(np.arctan2(gdir[1], gdir[0]))) + 90.0     # side view of the kick
    cam.distance, cam.elevation = 4.0, -22.0
    bid = m.body("ball").id
    every = max(1, int(round(1.0 / (fps * m.opt.timestep))))
    plan = np.asarray(plan, np.float64)
    dots_p = plan[::3, 0:2]
    dots_b = plan[::3, 11:13]
    vadr = m.jnt_dofadr[m.body_jntadr[bid]]
    frames, rec, touched_tick = [], [], -1
    gid = m.geom("ball_geom").id
    root = m.body("pelvis").rootid
    tick = 0
    for k in range(int(seconds / m.opt.timestep)):
        if k % r.control_decimation == 0:
            x = np.zeros(53, np.float32)                      # enough of the 53D state for kick_outcome
            x[0:3] = d.qpos[0:3]
            w, qx, qy, qz = d.qpos[3:7]
            yaw = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            x[3], x[4] = np.cos(yaw), np.sin(yaw)
            x[11:14] = d.xpos[bid]
            x[14:16] = d.qvel[vadr:vadr + 2]
            rec.append(x)
            r._run_policy_tick()
            r._handle_policy_tick_postprocess()
            tick += 1
            if r._should_stop_when_done():
                break
        d.ctrl[:] = r._pd_control()
        mujoco.mj_step(m, d)
        if d.qpos[2] < 0.45:
            pass                                              # keep filming a fall
        if touched_tick < 0:
            for c in d.contact[:d.ncon]:
                if gid in (c.geom1, c.geom2):
                    o = c.geom2 if c.geom1 == gid else c.geom1
                    if m.body_rootid[m.geom_bodyid[o]] == root:
                        touched_tick = tick
        if k % every == 0:
            cam.lookat[:] = 0.5 * (d.qpos[:3] + d.xpos[bid]) + np.array([0, 0, 0.15])
            ren.update_scene(d, camera=cam)
            for p in dots_p:
                _sphere(ren.scene, [p[0], p[1], 0.02], 0.025, [0.2, 0.5, 1.0, 0.8])
            for b in dots_b:
                _sphere(ren.scene, [b[0], b[1], 0.02], 0.025, [1.0, 0.55, 0.1, 0.9])
            _sphere(ren.scene, [goal[0], goal[1], 0.05], 0.10, [0.1, 0.9, 0.2, 0.9])
            frames.append(ren.render().copy())
    from g1_4d.kick_outcome import outcome
    rec = np.asarray(rec)
    oc = outcome(rec, touched_tick >= 0, touched_tick)
    disp = rec[-1, 11:13] - rec[0, 11:13]
    g = np.asarray(goal[:2]) - rec[0, 11:13]
    herr = float(np.degrees(np.angle(np.exp(1j * (np.arctan2(disp[1], disp[0]) - np.arctan2(g[1], g[0]))))))
    return frames, dict(info=info, outcome=oc["outcome"], kick_speed=float(oc["kick_speed"]), heading_err=herr)


def caption2(frame, top, bottom):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(frame)
    dr = ImageDraw.Draw(im)
    try:
        f1, f2 = ImageFont.truetype("DejaVuSans-Bold.ttf", 18), ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    dr.rectangle([0, 0, im.width, 26], fill=(0, 0, 0))
    dr.text((8, 3), top, fill=(255, 255, 255), font=f1)
    dr.rectangle([0, im.height - 24, im.width, im.height], fill=(0, 0, 0))
    dr.text((8, im.height - 21), bottom, fill=(255, 255, 255), font=f2)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True)
    ap.add_argument("--sim", required=True, help="full_eval sim json (to pick episodes by outcome)")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--problems", default="runs/full_eval/problems.npz")
    ap.add_argument("--pick", default="kick:3,touch:1,miss:1", help="outcome:count,... or p:<problem index>,...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="4D diffusion -> MLP -> CF-Track")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    P = np.load(os.path.join(ROOT, a.problems) if not os.path.isabs(a.problems) else a.problems)
    Z = np.load(os.path.abspath(a.plans), allow_pickle=True)
    all_rows = [r for r in json.load(open(os.path.abspath(a.sim)))["rows"] if r["key"][0] == a.arm]
    rows = [r for r in all_rows if not r.get("fallback")]
    picks = []
    if a.pick == "all":                                       # every problem, rejected plans included
        picks = sorted(all_rows, key=lambda r: int(r["key"][1][1:]))
        a.pick = ""
    for item in filter(None, a.pick.split(",")):
        oc, n = item.split(":")
        if oc == "p":                                         # p:<index> = a specific problem
            picks += [r for r in rows if r["key"][1] == f"p{int(n)}"]
            continue
        sel = [r for r in rows if r["outcome"] == oc]
        if oc == "kick":                                      # best-aimed first
            sel.sort(key=lambda r: abs(r["heading_err"] or 180))
        picks += sel[:int(n)]
    jobs = [dict(i=int(r["key"][1][1:]), row=r, plan=np.asarray(Z["plan"][int(r["key"][1][1:])], np.float32),
                 ball=P["ball"][int(r["key"][1][1:])], goal=P["goal_xy"][int(r["key"][1][1:])],
                 seed=int(P["seed"][int(r["key"][1][1:])]), out=out, label=a.label) for r in picks]
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for line in pool.imap(_render_job, jobs, chunksize=1):
                print(line, flush=True)
    else:
        for j in jobs:
            print(_render_job(j), flush=True)


def _render_job(j):
    import traceback
    try:
        return _render_one(**j)
    except Exception:
        return f"[render] problem {j['i']} ERROR {traceback.format_exc()}"


def _render_one(i, row, plan, ball, goal, seed, out, label):
    import imageio.v2 as imageio
    r, a_label = row, label
    if True:
        frames, res = render_episode(plan, ball, goal, seed, 10.0)
        what = res["outcome"].upper()                         # measured in THIS run
        if res["outcome"] != "miss":
            what += f": ball {res['kick_speed']:.1f} m/s, {abs(res['heading_err']):.0f} deg off goal"
        rejected = not bool(res["info"].get("ok", True))
        if rejected:
            what += "  [plan REJECTED -> scripted CFgen kick ran instead]"
        top = f"{a_label}, problem {i}"
        bottom = f"{what}   (blue = planned pelvis, orange = planned ball, green = goal)"
        path = os.path.join(out, f"p{i:03d}_{res['outcome']}{'_REJECTED' if rejected else ''}.mp4")
        imageio.mimsave(path, [caption2(f, top, bottom) for f in frames], fps=25, macro_block_size=1)
        same = "same as eval" if res["outcome"] == r["outcome"] else f"EVAL SAID {r['outcome']}"
        return (f"[render] {path} ({len(frames) / 25:.1f} s) {res['outcome']} {res['kick_speed']:.2f} m/s, "
                f"{res['heading_err']:+.0f} deg | {same}")


if __name__ == "__main__":
    main()
